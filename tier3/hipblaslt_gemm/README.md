# hipBLASLt GEMM on MI300X

The ROCm program requests one heuristic solution per configuration with a
32 MiB workspace limit. It calls `hipblasLtMatmul` with FP32 accumulation,
alpha 1, beta 0 and C and D aliased. The library chooses the actual dispatches.
Their names, count and geometry may depend on the library version.

## Workload

The matrices are row-major. `transpose` describes the logical A and B inputs,
respectively. The library sees the transposed product with operands reversed,
so logical NT becomes physical TN. The bias vector has N elements of the output
type. A bias epilogue adds this vector to every row before any GELU.

| Shape | M | N | K | Number of sizes |
| --- | ---: | ---: | ---: | ---: |
| square | S | S | S | 18 |
| tall_skinny | S | 256 | 256 | 18 |
| short_wide | 256 | S | 256 | 18 |
| large_k | 256 | 256 | S | 18 |
| projection | S | 4096 | 4096 | 20 |
| qkv | S | 12288 | 4096 | 20 |
| ffn_up | S | 11008 | 4096 | 20 |
| ffn_down | S | 4096 | 11008 | 20 |
| qk | S | S | 128 | 12 |
| pv | S | 128 | S | 12 |

S is `size` in elements. [params.json](params.json) defines a single set of
56 series and 980 configurations. Its sweep groups restrict the combinations.

- General shapes use FP16, BF16 and FP32. The square sweep includes all four
  transpose combinations. The other three use NN.
- The four projection and feed-forward shapes use FP16 and BF16 with or
  without bias. The FFN up projection also includes bias followed by GELU.
- The attention products use batch counts of 1, 8 and 32, FP16 and BF16,
  with NT for QK and NN for PV. Each batch has independent data.
- The square and four LLM shapes add 98 FP8 cases with logical NT and no bias.
  FP8 on gfx942 uses E4M3 FNUZ inputs, two FP32 device scales of 1 and FP16
  output. Other output types match the input type.

The host fills A, B and bias deterministically in physical storage order with
seeds 1, 2 and 3. [cases.h](cases.h) defines the integer hash. Values range
from −0.5 to 0.5 in steps of 1/16. The CPU checks the first, middle and last
rows at the first, middle and last columns of every batch after each repetition.
The tolerance is `t * (1 + abs(reference))` where t is 1e-5 for FP32, 0.002
for FP16 and 0.01 for BF16. The reference uses the tanh GELU approximation.

## Run

Use a ROCm development environment with hipBLASLt, hipcc and Python 3. Build
in this directory. The default single call is a 64 × 64 FP16 square GEMM.

```sh
make PLATFORM=rocm
./hipblaslt_gemm
BENCH_PARAM_size=128 BENCH_PARAM_shape=ffn_up BENCH_PARAM_dtype=bf16 \
  BENCH_PARAM_epilogue=bias_gelu ./hipblaslt_gemm
```

Ordinary `gpubench run --platform rocm --benchmark hipblaslt_gemm` uses a
fresh process per run. Set `--sweep-non-scaling=true` to select all the series.
The ordinary JSON events time the library call with HIP events and host timers.
Use kernel traces for calibration to exclude lazy library loading and host gaps.

## Profile a sweep

The dedicated sweep command amortizes process and library setup. It reuses
the same inputs and selected algorithm across repetitions of a case. Each
sample clears D, runs the suite vector warmer on separate data, then runs
one library call without a GEMM warmup. Keep the header when splitting the TSV
into disjoint chunks. Run these commands for each chunk with fresh output paths.

```sh
python3 cases.py > cases.tsv
rocprofv3 --kernel-trace --output-format csv --output-directory profile -- \
  ./hipblaslt_gemm --sweep cases.tsv --repeats 7 > runs.jsonl
python3 collect.py --plan cases.tsv --stdout runs.jsonl \
  --trace "$(find profile -name '*kernel_trace.csv' -print -quit)" \
  --gaps gaps.csv > measurements.jsonl
```

Sweep mode prints device buffer addresses and lengths in each info record
for kernel argument diagnostics. Keep the raw logs local. The collector
exports only configuration keys, repetition and launch numbers (both start
at one), symbol, grid and workgroup dimensions in threads, and timestamps
in nanoseconds. Trace records must show a completed same-GPU warmer before
each marker pair and a stable dispatch sequence across repetitions.
It rejects failed, partial, unverified and unheated runs. Setting
`BENCH_PARAM_vector_add_warmup=false` or `BENCH_PARAM_verify=false` is for
diagnostics only. The optional gaps file records the interval between the
last warmer completion and the first measured dispatch of each sample.

For a calibration reference, retain the software versions, GPU and clock
settings with the raw files. Group by the six case parameters and launch
number, then take the median of the seven durations `end_ns - start_ns`.
The interval between kernels is excluded.
