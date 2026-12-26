# Instruction, counter and matrix diagnostics on MI300X

The default MI300X manifest contains 504 configurations across the four
tests below. For all 527 configurations, pass `--full` to both `manifest`
and `collect`. This restores four scalar polling and 19 MFMA points. The
[memory return experiment](../tier1/memory_return_interference/hip/README.md)
uses the same collector with `--benchmark memory_return_interference`
and a separate placement pass.

All four Tier 1 tests load a gfx942 assembly kernel from an embedded code
object. Each measured dispatch includes its own device-side setup, any
conditioning specified below, and the result stores. The host fills the
output buffer with a sentinel and checks every output after the dispatch.

## Reproduce the measurements

On a dedicated MI300X with ROCm 10.2, build the programs and verify the
instruction streams using the linked images.

```sh
for name in instruction_fetch_interference scalar_atomic_service scalar_polling mfma_issue; do
    make -C "tier1/$name/hip" PLATFORM=rocm check-isa
done
python3 scripts/gfx942_diagnostics.py manifest > cases.json
```

To run one case, set `BENCH_PARAM_` variables and run the executable
directly. For example, this measures 128 additional iterations on each
of three probes while wave 0 jumps through a separate chain.

```sh
BENCH_PARAM_num_waves=4 BENCH_PARAM_interferer_state=cold BENCH_PARAM_probe_iterations=128 \
    tier1/instruction_fetch_interference/hip/instruction_fetch_interference
```

For calibration, record the software versions, Git revision, GPU identity
and previous clock settings. Configure both clock limits and verify
`MIN_CLK` and `MAX_CLK` on all eight XCDs before and after the run. The
collector requires an unused output directory. Use `--benchmark NAME` to
select one family. Restore the device settings after collection.

```sh
amd-smi set -L sclk max 1680
amd-smi set -L sclk min 1680
amd-smi metric --clock > clocks-before.txt
python3 scripts/gfx942_diagnostics.py collect measurements
amd-smi metric --clock > clocks-after.txt
```

The collector verifies the embedded image, shuffles cases within each
of five repetitions and enables CPU verification. Both `collect` and
`placement` skip the vector-add warmer by default. Use `--vector-add-warmup true`
to run it before each target. Fetch interference uses a fresh
process for every case and repetition.

For the scalar and MFMA sweeps only, this collector opts into the hosts'
`--batch FILE` mode. Each repetition starts a new process and loads the
module once. The first case in that repetition's shuffled order runs
with a freshly loaded module. Later cases may reuse resident code.
Every case resets the data and emits its own kernel
record and summary. Ordinary standalone and `gpubench` invocations
keep one launch and one summary per process. Analyze these protocols
separately because the initial instruction-cache state may differ.

Use `results.csv` and the saved `manifest.json` to pair the full argument
list, launch dimensions, symbol and code-object SHA-256 with simulator
runs. The [AMD clock protocol](amd_wave_clock.md) uses `duration_ns`
and writes positional medians to `<benchmark>-medians.jsonl`. Keep the
clocked objects for replay. In a separate `GPUBENCH_TIMER=rocprofv3`
campaign use the median of `end_ns - start_ns`. Host logs and traces are in the
individual run directories. Capture counters and instruction traces in
separate passes. Keep raw times when fitting slopes. A slope in ns
multiplied by 1.68 gives cycles at the reference frequency, which can
differ from the actual clock during a short kernel.

## Instruction fetch interference

One workgroup has 2, 4, 8 or 16 waves. Wave 0 first follows 16 indirect
jumps, one per 4 KiB code region, in a fixed shuffled order. The two chains
have identical layouts 64 KiB apart. Each node adds its index times
64 B to its page-relative placement to spread cache indices. The probe
waves preheat a two-line branch loop. After a single shared barrier,
wave 0 traverses the primary chain and all remaining waves perform
`probe_iterations` iterations without further synchronization.

- `hot` primes the primary chain. `cold` primes the disjoint twin.
  These names describe code paths. Actual hit rates depend on prefetch,
  placement, translation and replacement.
- The first node adds a distinct tag for the twin. The check covers
  both traversals by wave 0 and the warm-up and iteration count of every
  other wave, including the zero-iteration control.

Compare raw time against probe length for both conditions at each wave
count. Also compare each curve relative to its own zero-iteration point.
A flat region is consistent with overlap. Use ATT to see whether probes
actually issue while wave 0 waits, since the slowest wave determines
completion and both paths share issue and fetch bandwidth.

## Scalar atomic service

Each workgroup contains one wave. For group index `i`, the target
64-byte sector relative to a 4 KiB-aligned allocation is
`start_sector + (floor(i / 16) % sectors) * spacing_sectors`. The dword
index within the sector is zero for `spread=0` and `i % 16` for
`spread=1`. The 4,096 dwords start at 1,048,576.

Each wave issues one or eight operations with a wait after each.
`dec` uses returning `s_atomic_dec glc`. Controls use `s_load_dword glc`
or a single lane issuing returning `global_atomic_add` with −1.
Verification checks every address, every final word, and the sum of
observations at each word. The sum permits different legal orders of
concurrent decrements.

The alignment sweep includes four adjacent sectors shifted by 0–7
sectors at 1,152 waves. Compare the time difference between eight and
one operations, divided by seven and by the busiest sector's wave count.
This estimates incremental service cost under contention. It includes
loop overhead. The one-wave controls isolate dependence latency more
directly.

## Scalar polling

Use one wave per workgroup, unit sector spacing, zero offset and
`spread=1` with the same mapping. Each iteration does one coherent
scalar load followed by a wait. The `init` setting controls the previous
operation on the target dword.

| Mode | Initial dword | Before the loop | Value each load should see |
| --- | ---: | --- | ---: |
| clean | 1,048,576 | No device write | 1,048,576 |
| store | 1,048,577 | Scalar store of 1,048,576 and wait | 1,048,576 |
| dec | 1,048,576 | Returning scalar decrement and wait | 1,048,575 |

The store path issues `s_store_dword glc`, then `s_waitcnt lgkmcnt(0)`
before polling with `s_load_dword glc`. On gfx942 the store writes
through L1 and the load selects the L1 miss-and-evict policy. This
path therefore requires no explicit scalar cache writeback for that
store. See [AMD Instinct MI300 ISA, Chapter 8, Table 38](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf#page=67).

The store sentinel makes a lost write observable. Mutating modes assign
each wave its own word. Unvisited words must retain their initial values.
Compare slopes over 1–8 and 8–64 iterations. The initialization and
iteration count alone cannot establish which cache supplied a read.

## MFMA issue

One workgroup with 1, 4, 8 or 16 waves executes register-only matrix
operations with FP32 accumulation. FP16 and BF16 use 16×16×16. FP8
uses 16×16×32 E4M3 FNUZ. The body holds 16 consecutive MFMA instructions
with either one recurrent accumulator tile or four independent tiles
used round-robin. All inputs are one, so each element of each accumulator
must equal `K * instructions / chains` exactly.

Fit time against 64, 256, 1,024 and 4,096 instructions **per wave** for
each shape, wave count and chain count. The slope includes the loop
branch every 16 instructions and any contention between waves. Compare
the one-wave slope with ATT intervals between consecutive MFMAs inside
the unrolled body. Multi-wave slopes test resource sharing.
