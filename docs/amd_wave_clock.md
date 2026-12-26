# AMD calibration with wave clocks

This protocol measures execution inside the instrumented AMDGPU kernel. It
supports wave64 on MI300X (gfx942) and MI355X (gfx950). Validate each GPU
on hardware before promoting a new reference. The offline tests check
generation and decoding. They cannot establish hardware accuracy.

## Measurement

Each physical kernel dispatch yields one integer number of nanoseconds.
Each wave reads `s_memrealtime` before its original body, waits for outstanding
memory operations at the exit and reads the clock again. One lane then stores
the two 64-bit readings in its own transient slot. The collector requires a
complete set of valid records before computing

```text
duration_ns = (max(end_tick) - min(start_tick)) * 10
```

The wall clock runs at 100 MHz independently of the GFX clock. The tool checks
the agent's reported timestamp frequency. The span excludes inter-dispatch
gaps and work before the earliest start and after the latest end. A probe's
register pressure, waits, stores, and effects on subsequent waves and
dispatches can still affect this measurement. Compare with the exact same
instrumented code on the simulator. A clocked timing and a profiler timing
describe different intervals.

The default is five repetitions per configuration. Pair by benchmark,
configuration and physical launch position in submission order. Check kernel
identity, geometry, dynamic resources and warmup mode across repetitions and
take the median at each position. Two launches with the same symbol remain
separate. Tier 1 and 2 generic collection starts an independent process per
repetition. Library, DSL, generation and diagnostic sweeps keep their existing
batching and verification protocols. For a repeated experiment use the same
plan, toolchain, clock setting and GPU. Use an odd repeat count for smaller
smoke tests.

The generic ledger includes setup, primers, markers and ROCclr copy kernels.
The benchmark-specific export selects the measured launches, including the
second pointer chase after its primer. Replay those primers to establish the
same cache state. The PCIe host-transfer benchmark uses its original transfer
timing, tagged `transfer`. Copies implemented by a GPU kernel still appear as
individual clocked dispatches. Pure DMA has no wave samples.

## Running

Use a clean Linux ROCm build for each target. The reference workflow uses
ROCm 10.2 with ROCr tool headers, HIP, the ROCm LLVM tools
(`llvm-mc`, `llvm-objdump`, `llvm-cxxfilt`, `ld.lld`), Python 3.10+, C++17,
OpenSSL development headers and the dependencies of the chosen benchmark.
For example, on Ubuntu install `libssl-dev` and the Python packages below.
Build the selected benchmarks and any dedicated bundles for the same target.

```sh
python3 -m pip install -r common_hip/wave_clock/requirements.txt
export GPUBENCH_ARCH=gfx942     # gfx950 on MI355X
export GPUBENCH_LLVM=/opt/rocm/lib/llvm/bin
mkdir -p campaign
export GPUBENCH_CLOCK_OBJECTS="$PWD/campaign/objects"
python3 scripts/collect_rocm.py --output campaign/native --cpu-verify on \
    --benchmark dispatch_variants --case-ids 1,4,8
```

The output parent must exist. The host collector can set and restore GFX
limits and select a GPU. See `--gpu` and `--clock-mhz`. The default compact plan
and optional cache-line sweep apply to both GPU models. Use
`gpubench collect-dispatches --calibration --mi300x-compact --plan` to inspect
the plan, with the same benchmark filters as collection. For a subset,
`--case-ids` accepts strictly increasing one-based rows from the single
benchmark plan. The subset keeps those original row numbers as `source_case`.
The Go command does not change device clocks.

The same protocol is available in the special empty-kernel, direct AQL,
block-handoff, stride and instruction diagnostic collectors. To measure a
separate Tier 3–5 sweep, first follow that workload's build, library and input
preparation instructions. Use architecture-specific images and weights.
For instance, gfx950 uses OCP FP8, while gfx942 uses FNUZ. The verified v1.4
MI300X DSL bundle is accepted only by its exact sealed index digest. Its
catalog, case values and image hashes are still checked.

```sh
make -C tier3/hipblaslt_gemm PLATFORM=rocm
python3 scripts/collect_tier3.py hipblaslt_gemm --output campaign/lt
python3 tier4/dsl/collect.py --bundle "$DSL_BUNDLE" --output campaign/dsl
python3 tier5/llama_common/collect.py --bundle "$LLAMA_BUNDLE" --output campaign/llama
```

Use `--plan` with a subset TSV for a Tier 3 smoke test. A custom benchmark
can run directly under the collector, which captures **one process run**.

```sh
common_hip/wave_clock/collect.py -d campaign/probe -- ./my_hip_benchmark
```

The additional vector-add warmer is off by default. Algorithm-specific
setup, synchronization and verification stay with the benchmark. Ordinary
executions retain their normal timers. Set `GPUBENCH_TIMER=rocprofv3` for
legacy calibration and use a separate output directory. Neither a missing
probe nor an invalid object triggers an automatic change of timing mode.
Avoid loading additional HSA tools into clocked runs.

## Replay and files

Archive the results together with the **entire object directory**. It
defaults to `objects/` under the collection unless `GPUBENCH_CLOCK_OBJECTS`
selects a shared absolute path. Only share an object directory within one
trusted collection and tool version. Treat it as executable content.

* `clock_kernel_trace.csv` has one duration per physical launch. Use
  `Dispatch_Id` for ordering. `Kernel_Symbol` is the exact byte
  spelling of the symbol, including C++ mangling when present. `Kernel_Name`
  is for display and matcher compatibility. Each row binds the source and
  clocked SHA-256, architecture, grid, workgroup, group and private segment
  sizes, queue and agent. No individual wave traces are written to disk.
* The generic collector writes `medians.jsonl` after validating all requested
  cases. Tier 3 also keeps operator and optional runtime-copy results.
  Tier 4 and 5 use their existing `measurements.jsonl` output for positional
  medians. Special collectors retain their native CSV or JSONL layouts.
  `scripts/export_dispatch_reference.py` includes a `replay` entry for each
  clocked launch in template order.
* `<Object_SHA256>.hsaco` is the exact code object loaded into ROCr.
  `<Object_SHA256>.json` describes ABI `wave-clock-v1`. A
  `<source>-<descriptor>-<generator>.idx` file ties the source descriptor
  and generator digest to the selected object and argument layout.
  Verify the hashes and layout before using a result. Only the selected
  symbol in each output image is intended for replay.

Prepare the same original kernel arguments from the workload. Copy
`copy_size` bytes into a zeroed, aligned kernarg allocation, maintaining
the original argument offsets and preload settings. `original_size` comes
from the metadata, including any padding. The 32-byte little-endian trailer
starts at `align_up(original_size,16)`. Supply the following fields.

| Byte offset in trailer | Type | Value |
| --- | --- | --- |
| 0 | uint64 | Output address in CPU fine-grained kernarg memory |
| 8 | uint32 | Workgroups in X |
| 12 | uint32 | Workgroups in X times workgroups in Y |
| 16 | uint32 | Ceiling of threads per workgroup divided by 64 |
| 20 | uint32 | Local size in X |
| 24 | uint32 | Local size in X times local size in Y |
| 28 | uint32 | Zero |

The output starts at `align_up(kernarg_size,64)` relative to the allocation.
Reserve one zeroed 16-byte slot per wave, with X varying fastest in both
the workgroup and thread indices. Each slot holds a uint64 start and end in
ticks. Read after completion and discard after validation and reduction.
The simulator should reject a different binary, symbol, architecture,
layout, workgroup/grid, incomplete coverage or nonpositive span.

## Implementation boundaries

A ROCr tool is loaded only into the benchmark subprocess. It observes the
actual AQL dispatches from HIP and direct queues and resolves the selected
descriptor in the loaded image. The clocked object keeps preloaded arguments
and the compatible entry. The normal instrumenter retains the target body
address. A self-contained assembly library can instead supply a standalone
selected kernel with its original relative call offsets. Unsupported resource
layouts, branch ranges, unrecognized images and nonuniform grids fail closed.
Partial final waves in uniform workgroups are supported.

The tool retains the original application packets' completion signals and
fence fields. A trailing system-release barrier per intercepted dispatch batch
protects the measurement memory, including when a dispatch has no signal.
The callback only retires completed batches. Queue teardown drains outstanding
work. This extra barrier can change inter-batch overlap. The per-process
scratch limit is 2 GiB. Reduce batch size if the outstanding records exceed
that budget. No wait for deferred submission occurs within the callback.
Absolute dispatch boundaries are transient and used to check marker order.
Permanent timing fields contain only durations.
