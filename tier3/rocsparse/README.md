# rocSPARSE CSR products on MI300X and MI355X

The [manifest](params.json) defines eight series and 88 configurations.
All operands use FP32 values. Sparse indices and row offsets are zero-based
INT32. Each left matrix A is square with dimension n and exactly 5n entries.

| Operation | Timed stage | Right operand B | Sizes | Cases |
| --- | --- | --- | --- | ---: |
| `spmv` | CSR row-split compute | n-vector | 32–2,048 | 24 |
| `spmm` | CSR row-split compute | n×16 or n×64 dense | 32–2,048 | 48 |
| `spgemm_numeric` | **Numeric only** | n×n sparse | 32–512 | 16 |

Each call computes C = AB with no transposes. Dense matrices are row-major.
The host uses alpha 1 and beta 0 for the dense outputs. For SpGEMM, a null
beta disables addition. The required unused D descriptor aliases A.

**SpGEMM measures reuse of a fixed symbolic structure.** The host computes
row offsets and column indices once using the NNZ and symbolic stages before
the first repetition. It retains the descriptor and workspace for subsequent
numeric calls. The reported duration excludes the symbolic work and does
not represent an end-to-end sparse matrix multiplication.

## Data and verification

Both A patterns have the same number of entries.

- `banded` uses five cyclic diagonals centered on each row.
- `irregular` repeats row lengths 1, 8, 3, 8, 2, 8, 4, 6 and steps
  5, 7, 11, 13, 17, 19, 23, 29. Row r starts at column
  `(37*r + 11) % n` and advances modulo n. All steps are coprime to n.

Sparse B is cyclic bidiagonal. Its row r touches r and `(r+1) % n`.
Therefore each sparse output row has at most 16 entries. All CSR column
lists are sorted. The [generator](cases.h) uses the [shared input hash](../blas_common/input.h)
with seed 1 for A and 2 for B over flat storage indices. Sparse values add
one to the hash so no stored entry is zero.

The CPU computes the full reference before the timed calls. For SpGEMM
it verifies row offsets and column indices immediately after symbolic
setup and again after each numeric call. Every repetition checks all
output values exactly. Products are multiples of 1/256 and all sums fit
in the FP32 significand.

## Build and run

Use hipcc, the rocSPARSE development package and Python 3. Run these
commands from the benchmark directory. The default is banded 64×64 SpMV.

```sh
make PLATFORM=rocm
./rocsparse
BENCH_PARAM_operation=spmm BENCH_PARAM_pattern=irregular BENCH_PARAM_rhs=64 ./rocsparse
BENCH_PARAM_operation=spgemm_numeric BENCH_PARAM_size=512 ./rocsparse
```

The suite command is `gpubench run --platform rocm --benchmark rocsparse --sweep-non-scaling=true`.

## Collect kernel traces

Run from the operator directory after a clean build for the selected
`GPUBENCH_ARCH` (`gfx942` or `gfx950`). Follow the
[AMD collection protocol](../../docs/amd_wave_clock.md).

```sh
python3 ../../scripts/collect_tier3.py rocsparse --output campaign-rocsparse
```

The default collector verifies five repetitions and writes the positional
median `duration_ns` for each physical launch to `medians.jsonl`. Keep
`objects/` (or the shared `GPUBENCH_CLOCK_OBJECTS`) with the results for exact
binary replay. Use `--plan cases.tsv` to select rows. For a separate legacy
campaign set `GPUBENCH_TIMER=rocprofv3`.

In clock mode `medians.jsonl` includes the runtime copy at its physical
launch position. `measurements.jsonl` and `runtime.jsonl` retain separate
operator and copy samples.

### Shared-process diagnostic

The manual sweep below shares a process across samples. For calibration
with either timer, use `collect_tier3.py` above. It starts a fresh process
for each configuration and repetition.

Use a fresh profile directory and record the GPU, clocks, ROCm and
rocSPARSE versions. The reference GFX clock target is 1,680 MHz.
To profile a subset, retain the TSV header and select complete rows.

```sh
python3 cases.py > cases.tsv
BENCH_PARAM_verify=true \
  rocprofv3 --kernel-trace --output-format csv --output-directory profile -- \
  ./rocsparse --sweep cases.tsv --repeats 5 > runs.jsonl
python3 collect.py --repeats 5 --plan cases.tsv --stdout runs.jsonl \
  --trace "$(find profile -name '*kernel_trace.csv' -print -quit)" \
  --runtime runtime.jsonl --gaps gaps.csv > measurements.jsonl
```

Each repetition clears the output values. Set `BENCH_PARAM_vector_add_warmup=true`
to enable vector-add warmup on separate storage. There is no product warmup. The collector validates
the full dispatch sequence between synchronized markers before separating
operator kernels from runtime work. Keep the original profiler CSV.

For numeric SpGEMM, rocSPARSE reads group sizes back to the CPU to choose
the compute kernel. On MI300X with ROCm 10.2 this transfers 48 bytes from
workspace offset 1,024. The first 11 INT32 values are row counts by group
and the last is the largest output row length (6 banded, 16 irregular).
The runtime dispatches `__amd_rocclr_copyBuffer` before the numeric kernel.
The collector archives that specific prefix separately in `runtime.jsonl`
with its timestamps and geometry. It rejects any unexpected runtime
dispatch. The original trace and sidecar retain the transfer cost that
a compute-only simulation omits.

Use the median of five device durations (`end_ns - start_ns`) per
configuration and one-based **operator** launch index in
`measurements.jsonl`. The numeric result excludes the group-size
transfer and host synchronization delay. With warmup enabled, the optional gaps file measures
the interval from warmer completion to the first enclosed dispatch, including a runtime copy
when present. Keep raw host logs local because they include buffer
addresses for ABI diagnostics. Exported measurements omit addresses.
