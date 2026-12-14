# AITER RoPE and SiLU on MI300X

The [RoPE](../aiter_rope/) and [SiLU](../aiter_silu_and_mul/) workloads
each invoke one unmodified AMD kernel using AITER v0.1.32. Run the commands
below from the desired workload directory. The suite also discovers both as
ROCm-only Tier 3 benchmarks. Each has 21 token counts, two widths or head
counts and two data types. The full sweep has 84 cases per workload.

## Build

Use a ROCm development environment with hipcc, rocPRIM headers, ROCm LLVM
tools and Python 3.9 or newer. [fetch.py](fetch.py) pins ROCm/aiter commit
`3ac62c8c470be1bb19582c351044d36311e043cf`. It fetches the required files
and MIT license into `tier3/.aiter-cache` and checks [SHA-256 hashes](sources.json)
on every build. For an offline build, run `python3 ../aiter_common/fetch.py`
beforehand and include the cache as well as the workload, `tier3/aiter_common`
and `common_hip` directories. Neither workload requires PyTorch.

```sh
make PLATFORM=rocm
op=$(basename "$PWD")
BENCH_PARAM_rows=256 BENCH_PARAM_dtype=bf16 "./$op"
```

## Measure and archive

Use a fresh output directory per chunk. The TSV can be split into disjoint
subsets with the header retained. The hardware baseline uses MI300X at
configured minimum and maximum GFX clocks of 1,680 MHz. Record the clock
settings and ROCm versions with the trace.

```sh
op=$(basename "$PWD")
python3 ../aiter_common/cases.py > cases.tsv
BENCH_PARAM_vector_add_warmup=true rocprofv3 --kernel-trace --output-format csv \
  --output-directory profile -- "./$op" --sweep cases.tsv --repeats 7 > runs.jsonl
python3 ../aiter_common/collect.py --plan cases.tsv --stdout runs.jsonl \
  --trace "$(find profile -name '*kernel_trace.csv' -print -quit)" > measurements.jsonl
make extract
```

The collector checks each host case, verification status, same-GPU vector-add
warmer, kernel specialization, launch geometry and dispatch timestamps.
For each case use the median of the seven `end_ns - start_ns` values. The
host JSON events are for normal suite runs. Keep the profiled executable,
`.build/$op.hsaco` from that executable, matching hashes, build revision,
`../.aiter-cache/LICENSE`, host log and raw trace. If necessary, supply
`LLVM_BIN` to `make extract` to select the ROCm LLVM tools.

## Verification

Every repetition reuses the deterministic input, clears the output, and runs
the suite vector warmer on separate storage before the target. No workload
warmup is performed. The flat input uses the RMSNorm hash with seed 1,
scaled by four to give multiples of 1/4 from −2 through 2. CPU verification
checks the entire output for at most 4,096 elements, otherwise all columns
of the first, middle and final rows. The absolute tolerance is
`t * (1 + abs(reference))` with 0.002 for FP16 and 0.01 for BF16.
