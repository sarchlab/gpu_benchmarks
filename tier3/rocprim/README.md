# rocPRIM device algorithms on MI300X and MI355X

Each of the four series runs the same 16 input lengths, for 64
[configurations](params.json). The lengths range from 32 to 32,768
elements and include partial blocks around powers of two. Each call
uses the native rocPRIM device API with its default tuning parameters.

| Operation | Input | Output |
| --- | --- | --- |
| `reduce` | uint32 | One unsigned sum with initial value zero |
| `inclusive_scan` | uint32 | Inclusive prefix sums |
| `radix_sort_keys` | uint32 | Ascending keys using all 32 bits |
| `histogram_even` | uint32 values in [0, 256) | 256 uint32 counts |

## Build and run

Use hipcc, ROCm with rocPRIM headers and Python 3. Run the commands
from this directory. A single invocation defaults to a 1,024-element
reduction.

```sh
make PLATFORM=rocm
./rocprim
BENCH_PARAM_operation=inclusive_scan BENCH_PARAM_size=4097 ./rocprim
BENCH_PARAM_operation=radix_sort_keys BENCH_PARAM_size=32768 ./rocprim
```

The suite command is `gpubench run --platform rocm --benchmark rocprim --sweep-non-scaling=true`.

## Collect and verify

Run from the operator directory after a clean build for the selected
`GPUBENCH_ARCH` (`gfx942` or `gfx950`). Follow the
[AMD collection protocol](../../docs/amd_wave_clock.md).

```sh
python3 ../../scripts/collect_tier3.py rocprim --output campaign-rocprim
```

The default collector verifies five repetitions and writes the positional
median `duration_ns` for each physical launch to `medians.jsonl`. Keep
`objects/` (or the shared `GPUBENCH_CLOCK_OBJECTS`) with the results for exact
binary replay. Use `--plan cases.tsv` to select rows. For a separate legacy
campaign set `GPUBENCH_TIMER=rocprofv3`.

### Shared-process diagnostic

The manual sweep below shares a process across samples. For calibration
with either timer, use `collect_tier3.py` above. It starts a fresh process
for each configuration and repetition.

The host queries temporary storage before measurement. It allocates
separate input, output and scratch buffers. Each repetition restores
the input, fills the output bytes with 0xff and zeros the scratch.
Set `BENCH_PARAM_vector_add_warmup=true` to enable vector-add warmup. The host runs
the selected algorithm once without warmup. Scratch is preserved
between all dispatches of that call.

Record GPU, clock and compiler settings and the rocPRIM version. The
MI300X reference targets 1,680 MHz. Use a fresh trace directory for
each collection. The TSV can be split into disjoint chunks with the
header retained.

```sh
python3 cases.py > cases.tsv
BENCH_PARAM_verify=true \
  rocprofv3 --kernel-trace --output-format csv --output-directory profile -- \
  ./rocprim --sweep cases.tsv --repeats 5 > runs.jsonl
python3 collect.py --repeats 5 --plan cases.tsv --stdout runs.jsonl \
  --trace "$(find profile -name '*kernel_trace.csv' -print -quit)" \
  --gaps gaps.csv > measurements.jsonl
make extract
```

Keep the executable and its exact code object `.build/rocprim.hsaco`
together. If necessary, set `LLVM_BIN` to the directory containing the
ROCm LLVM tools when invoking `make extract`. The raw host log includes
device addresses for local diagnostics. The collector omits addresses and
keeps the ordered physical dispatches between synchronized markers. It
checks host verification, vector warmers, dispatch count, kernel name
and geometry across repetitions. Use the median of five device
durations (`end_ns - start_ns`) per configuration and launch index.

The [generator and CPU reference](cases.h) use all bits of the unsigned
index hash with seed 1. The histogram uses the low eight bits. Both
sums wrap modulo 2³². Every repetition checks all output elements for
exact equality, including empty histogram bins.
