# rocBLAS on MI300X and MI355X

One benchmark covers six series and 72 configurations. These [parameters](params.json)
use the native column-major BLAS convention. The transpose flags describe the
operands as passed to rocBLAS.

| API | Operation | Transpose | Batch count | Cases |
| --- | --- | --- | ---: | ---: |
| `rocblas_sgemv` | FP32 matrix-vector product | N, T | 1 | 24 |
| `rocblas_sgemv_strided_batched` | FP32 matrix-vector products | N, T | 8 | 24 |
| `rocblas_dgemm` | FP64 matrix-matrix product | NN, NT | 1 | 24 |

SGEMV sweeps square matrices from 32 through 2,048 rows. Both vectors
have unit increment. Batches are contiguous and independent, with a matrix
stride of size squared and vector strides of size. DGEMM uses square
matrices from 16 through 256 rows. All leading dimensions equal size.

The host sets alpha to 1 and beta to 0, supplies a 32 MiB workspace and
uses the library's default kernel selection. Matrix A and the right-hand
input (vector x or matrix B) use [the same hash as hipBLASLt](../blas_common/input.h)
with seeds 1 and 2 over the flat storage index, including the batch offset.
Input values are multiples of 1/16 in [−0.5, 0.5]. The host computes every
output on the CPU once per configuration and compares every result exactly
after each repetition. Even the longest FP32 dot product fits exactly on
the 1/256 grid.

## Build and run

Use hipcc with rocBLAS development headers and Python 3. Run the commands
from this directory. The default case is one non-transposed 64 × 64 SGEMV.

```sh
make PLATFORM=rocm
./rocblas
BENCH_PARAM_size=512 BENCH_PARAM_transpose=T BENCH_PARAM_batch_count=8 ./rocblas
BENCH_PARAM_size=128 BENCH_PARAM_operation=dgemm BENCH_PARAM_transpose=NT ./rocblas
```

For normal suite runs use `gpubench run --platform rocm --benchmark rocblas`
with `--sweep-non-scaling=true` to include every series. The single-call
events report library call times. Use the kernel trace for calibration.

## Profile and verify

Run from the operator directory after a clean build for the selected
`GPUBENCH_ARCH` (`gfx942` or `gfx950`). Follow the
[AMD collection protocol](../../docs/amd_wave_clock.md).

```sh
python3 ../../scripts/collect_tier3.py rocblas --output campaign-rocblas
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

Use a fresh output directory and record the GPU, clocks, ROCm and rocBLAS
versions. The MI300X reference uses a GFX clock target of 1,680 MHz.
For smaller runs, split the plan into disjoint files and retain the header.

```sh
python3 cases.py > cases.tsv
BENCH_PARAM_verify=true \
  rocprofv3 --kernel-trace --output-format csv --output-directory profile -- \
  ./rocblas --sweep cases.tsv --repeats 5 > runs.jsonl
python3 collect.py --repeats 5 --plan cases.tsv --stdout runs.jsonl \
  --trace "$(find profile -name '*kernel_trace.csv' -print -quit)" \
  --gaps gaps.csv > measurements.jsonl
```

Each repetition clears the output. Set `BENCH_PARAM_vector_add_warmup=true`
to enable the optional vector-add warmer. There is no BLAS warmup. The collector keeps **every**
dispatch strictly between the `lt_begin` and `lt_end` markers, including
reductions and fixups. The result contains the configuration, repetition
and one-based launch index, kernel symbol, grid and workgroup dimensions
in threads, and device start and end times in nanoseconds. Take the median
of five durations per configuration and launch index. The collector
rejects warmer mismatches, unverified results and changing dispatch sequences.

The raw sweep info records contain device addresses and lengths for local
ABI checks. The output buffer is called `d` for both y and C. Keep the
raw logs local. The exported measurements omit addresses.
