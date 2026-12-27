# rocFFT complex transforms on MI300X and MI355X

Each call executes one out-of-place, unnormalized forward plan in FP32.
Complex numbers are interleaved, with contiguous batches and no padding.
The [manifest](params.json) covers 29 configurations. `size` is the edge
length in **complex elements**, so each transform has `size^rank` points.

| Rank | Edge lengths | Batch counts | Cases |
| --- | --- | --- | ---: |
| 1D | 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 | 1, 8 | 18 |
| 2D | 4, 8, 16, 32, 64, 128 | 1 | 6 |
| 3D | 2, 4, 8, 16, 32 | 1 | 5 |

## Run

Use hipcc, the rocFFT development package and Python 3. Run these
commands from the benchmark directory. The default invocation executes
one 32-point 1D transform.

```sh
make PLATFORM=rocm
./rocfft
BENCH_PARAM_size=1024 BENCH_PARAM_batch_count=8 ./rocfft
BENCH_PARAM_size=16 BENCH_PARAM_rank=3 ./rocfft
```

The suite command is `gpubench run --platform rocm --benchmark rocfft --sweep-non-scaling=true`.
The host creates a native rocFFT plan and its requested work buffer for
each configuration. Plan creation and any twiddle table setup occur before
the timed repetitions. The plan selects its kernels according to the library
version and device. Keep the GPU model, clocks, ROCm and rocFFT versions
with each trace.

## Collect kernel traces

Run from the operator directory after a clean build for the selected
`GPUBENCH_ARCH` (`gfx942` or `gfx950`). Follow the
[AMD collection protocol](../../docs/amd_wave_clock.md).

```sh
python3 ../../scripts/collect_tier3.py rocfft --output campaign-rocfft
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

Use a fresh output directory. Each repetition restores the input,
resets the output and workspace and optionally warms separate storage
with `BENCH_PARAM_vector_add_warmup=true`. There is no FFT warmup. The MI300X calibration target
is 1,680 MHz. For shorter runs, split the TSV into disjoint subsets with
a header in each file.

```sh
python3 cases.py > cases.tsv
BENCH_PARAM_verify=true \
  rocprofv3 --kernel-trace --output-format csv --output-directory profile -- \
  ./rocfft --sweep cases.tsv --repeats 5 > runs.jsonl
python3 collect.py --repeats 5 --plan cases.tsv --stdout runs.jsonl \
  --trace "$(find profile -name '*kernel_trace.csv' -print -quit)" \
  --gaps gaps.csv > measurements.jsonl
```

Keep every physical dispatch between the synchronized `lt_begin` and
`lt_end` markers. Compute the median of the five device durations
(`end_ns - start_ns`) by configuration and one-based launch index.
The collector checks full verification, warmers, dispatch order, kernel
names and geometry across repetitions. With warmup enabled, `gaps.csv` records the interval
from the end of the warmer to the first target. Raw host logs include
buffer addresses for local ABI diagnostics. The exported measurements
omit addresses.

## Verification

The real and imaginary components use the [shared input hash](../blas_common/input.h)
with seeds 1 and 2 respectively. The flat complex index continues across
batches. The [CPU reference](cases.h) runs a double-precision radix-2 FFT
along each dimension. Every repetition checks all complex output values.
For N points per transform, the absolute complex error must be at most
`5e-5 * (1 + sqrt(N) + abs(reference))`. The CPU test compares small
plans with a direct multidimensional DFT.
