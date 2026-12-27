# AITER RMSNorm on MI300X and MI355X

This workload calls the [AITER OPUS RMSNorm launcher](https://github.com/ROCm/aiter/blob/3ac62c8c470be1bb19582c351044d36311e043cf/csrc/include/rmsnorm.h)
from ROCm/aiter v0.1.32 directly. It takes contiguous row-major input and a
weight per column. Each invocation dispatches one kernel on the default stream.
There is no dependency on PyTorch.

## Inputs

The scaling parameter `rows` counts tokens. [params.json](params.json) covers
34 row counts from 1 to 4,096 for each of 16 series, or 544 configurations.
Each series fixes the input/output storage type (`fp16` or `bf16`), `hidden`
elements per row (1,024, 4,095, 4,096 or 8,192), and `mode`:

- `plain` normalizes the input, z = x.
- `add` first adds a residual, z = x + residual, and stores z in a separate
  output without overwriting either input.

Both return `y = z * rsqrt(mean(z²) + 1e-5) * weight` per row, with
`model_sensitive=0` and `gemma=0`. The 4,095-column control selects the
scalar specialization. All other widths use eight elements per vector.
The launcher changes its thread budget from 1,024 to 256 at 256 rows.
The sweep samples both sides of that boundary.

The integer hash in `aiter_rmsnorm.hip` generates x, weight and residual
in physical index order with seeds 1, 2 and 3 respectively. The weight
adds 1 to the hash value. Each repetition clears both allocated outputs
and checks all columns of the first, middle and last rows against a CPU
reference. Outputs of at most 4,096 elements are checked in full. The
normalized output tolerance is `t * (1 + abs(reference))` with 0.002 for
FP16 and 0.01 for BF16. The residual sum must match exactly.

## Build and run

Run these commands in this directory with ROCm development tools and Python 3.
The first build downloads the five required headers and the MIT license
from the pinned upstream commit. [fetch.py](fetch.py) verifies every SHA-256.
For an offline build, run `python3 fetch.py` beforehand and copy the hidden
`.aiter` directory with the benchmark.

```sh
make PLATFORM=rocm
BENCH_PARAM_rows=256 BENCH_PARAM_hidden=4096 BENCH_PARAM_dtype=bf16 \
  BENCH_PARAM_mode=add ./aiter_rmsnorm
```

A regular invocation runs one case once and emits the suite HIP event and
host timers. Use the following kernel traces for calibration.

## Collect and reproduce

Run from the operator directory after a clean build for the selected
`GPUBENCH_ARCH` (`gfx942` or `gfx950`). Follow the
[AMD collection protocol](../../docs/amd_wave_clock.md).

```sh
python3 ../../scripts/collect_tier3.py aiter_rmsnorm --output campaign-aiter_rmsnorm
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

```sh
python3 cases.py > cases.tsv
rocprofv3 --kernel-trace --output-format csv \
  --output-directory profile -- ./aiter_rmsnorm --sweep cases.tsv --repeats 5 > runs.jsonl
python3 collect.py --repeats 5 --plan cases.tsv --stdout runs.jsonl \
  --trace "$(find profile -name '*kernel_trace.csv' -print -quit)" > measurements.jsonl
make extract
```

Split the plan into disjoint subsets with the header preserved if needed.
Use a fresh output directory and host log per subset. Set `BENCH_PARAM_vector_add_warmup=true`
to enable vector-add warmup before every measured dispatch. There is no RMSNorm
warmup. The collector checks the case keys, verification status, warmup
setting, timestamps, kernel specialization and launch geometry. Each JSON line
records one dispatch, with one-based repetition and launch numbers. For each
configuration take the median of the five `end_ns - start_ns` values.

Archive the executable, the extracted `.build/aiter_rmsnorm.hsaco`, their
hashes, `.aiter/LICENSE`, the GPU and clock settings, ROCm tool versions,
source revision, plans, logs and raw traces. Override `LLVM_BIN` for
`make extract` if the ROCm LLVM tools are installed outside
`/opt/rocm/llvm/bin`. Simulation must use the extracted object from the
measured executable.
