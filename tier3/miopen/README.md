# MIOpen forward inference on MI300X and MI355X

The [manifest](params.json) contains 84 FP32 configurations. Each of the
seven series uses 12 spatial sizes. The tensors are contiguous in NCHW or
NCDHW order and the batch size is one.

| Operation | Input channels | Output channels | Filter | Spatial edge |
| --- | ---: | ---: | --- | --- |
| `conv2d` | 16 | 16 | 1×1 or 3×3 | 4–64 |
| `conv3d` | 4 | 8 | 3×3×3 | 3–16 |
| `batchnorm` | 16 | 16 | none (`kernel_size=0`) | 4–64 |

Convolutions are cross-correlations with unit stride and dilation, zero
padding of half the filter edge rounded down, and no bias or activation.
Batch normalization uses spatial inference, alpha 1, beta 0 and epsilon
1e-5. All channels use their own supplied mean, variance, scale and bias.

## Solver selection

Use the `solver` non-scaling parameter to compare algorithm families.
Both convolution dimensions include `direct` and `implicit_gemm`. BatchNorm
uses `native`. The preferred MI300X solution IDs are 85 for direct,
137 for 2D implicit GEMM and 138 for 3D implicit GEMM. Availability can
change with library version, hardware and performance database.

The host queries MIOpen for every size in the requested series, including
during partial sweeps. If the preferred ID is unavailable across the
series, the host chooses the lowest common solver ID in the same family.
If no ID is common, it uses MIOpen's first candidate in that family per
size. An unavailable family fails the case. The host compiles each selected
solution before the first repetition and calls
`miopenConvolutionForwardImmediate` for each measured repetition.

The collector exports the selected algorithm, solution ID, workspace
bytes and a fallback flag indicating an ID other than the preferred one.
BatchNorm uses `miopenBatchNormalizationForwardInference` with
`bn_spatial` and ID 0 denoting the absence of a convolution solver.
Keep the actual kernel names and launch geometry with the results.

## Build and run

Use hipcc, MIOpen development headers and Python 3. Run these commands
from the benchmark directory. The default call uses a 3×3 filter on an
8×8 image.

```sh
make PLATFORM=rocm
./miopen
BENCH_PARAM_operation=conv3d BENCH_PARAM_size=6 BENCH_PARAM_solver=implicit_gemm ./miopen
BENCH_PARAM_operation=batchnorm BENCH_PARAM_kernel_size=0 BENCH_PARAM_solver=native ./miopen
python3 cases.py > cases.tsv
./miopen --solutions cases.tsv > solutions.tsv
```

The last command lists convolution candidates without executing the
workload. The columns are size, operation, kernel size, requested solver, candidate family,
solution ID, workspace bytes and a selection flag. The ordinary suite
entry is `gpubench run --platform rocm --benchmark miopen --sweep-non-scaling=true`.

## Collect kernel traces

Run from the operator directory after a clean build for the selected
`GPUBENCH_ARCH` (`gfx942` or `gfx950`). Follow the
[AMD collection protocol](../../docs/amd_wave_clock.md).

```sh
python3 ../../scripts/collect_tier3.py miopen --output campaign-miopen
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

Use a fresh trace directory. Record the GPU, ROCm and MIOpen versions,
clock settings and solver list with the run. The MI300X calibration target
is 1,680 MHz. Each repetition resets the output and invokes the operator
once. Set `BENCH_PARAM_vector_add_warmup=true` to enable the optional
vector-add warmer on separate storage. The sweep TSV may be split into disjoint chunks with
the header retained.

```sh
python3 cases.py > cases.tsv
BENCH_PARAM_verify=true \
  rocprofv3 --kernel-trace --output-format csv --output-directory profile -- \
  ./miopen --sweep cases.tsv --repeats 5 > runs.jsonl
python3 collect.py --repeats 5 --plan cases.tsv --stdout runs.jsonl \
  --trace "$(find profile -name '*kernel_trace.csv' -print -quit)" \
  --gaps gaps.csv > measurements.jsonl
```

Use the median of five device durations (`end_ns - start_ns`) for
each configuration and launch index. All dispatches between `lt_begin`
and `lt_end` are retained, excluding host delays. The collector verifies
the warmer, markers, launch order, kernel names and grid stability. MIOpen may report overlapping
dispatch intervals on one queue. The collector requires ordered start times
and positive durations fully within the markers. The sum of individual
launch durations can therefore exceed elapsed time. With warmup enabled, check
`gaps.csv` for long gaps between the warmer and first target, especially
when the library kernel cache is cold. The raw host logs include tensor
addresses for local ABI diagnostics. The exported data omits addresses.

## Verification

The host generates exact multiples of 1/16 using the [shared index
hash](../blas_common/input.h) in physical storage order. Input and
convolution weights use seeds 1 and 2. BatchNorm scale, bias, mean and
variance use seeds 3 through 6, adding one to scale and variance.
The [CPU reference](cases.h) computes all outputs once per configuration.
Each repetition checks every result with absolute tolerance
`1e-5 * (1 + abs(reference))`.
