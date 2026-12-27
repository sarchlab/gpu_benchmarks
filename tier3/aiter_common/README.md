# AITER operators on MI300X and MI355X

Run the commands below from the desired workload directory. These ROCm-only
Tier 3 operators each use one kernel from AMD AITER v0.1.32. None requires
PyTorch. The AITER source and object revisions are pinned separately from
the ROCm compiler version. Before building, export `GPUBENCH_ARCH=gfx942`
for MI300X or `GPUBENCH_ARCH=gfx950` for MI355X. Clean when switching
targets. MI355X hardware validation is pending, including selection at
the CU-count threshold.

| Operator | Scaling axis | Fixed parameters | Cases |
| --- | --- | --- | ---: |
| [RoPE](../aiter_rope/) | rows | heads, dtype | 84 |
| [SiLU and multiply](../aiter_silu_and_mul/) | rows | width, dtype | 84 |
| [Per-token quantization](../aiter_per_token_quant/) | rows | width, output dtype | 72 |
| [MoE routing](../aiter_moe_topk/) | rows | experts, BF16 logits | 24 |
| [Causal prefill](../aiter_flash_attention/) | tokens | KV heads | 36 |
| [Paged decode](../aiter_paged_attention/) | context | batch | 48 |

## Build RoPE, SiLU, quantization and MoE routing

Use a ROCm development environment with hipcc, rocPRIM headers, ROCm LLVM
tools and Python 3.9 or newer. [fetch.py](fetch.py) pins ROCm/aiter commit
`3ac62c8c470be1bb19582c351044d36311e043cf`. It fetches the required files
and MIT license into `tier3/.aiter-cache` and checks [SHA-256 hashes](sources.json)
on every build. For an offline build, run `python3 ../aiter_common/fetch.py`
beforehand and include the cache as well as the workload, `tier3/aiter_common`
and `common_hip` directories.

```sh
make PLATFORM=rocm
op=$(basename "$PWD")
BENCH_PARAM_rows=256 "./$op"
```

## Build FlashAttention and paged attention

Both [causal prefill](../aiter_flash_attention/) and [paged decode](../aiter_paged_attention/)
load a precompiled target-specific kernel from the same upstream revision via
`hipModuleLoadData`. From the operator directory, use hipcc and Python 3.9+.

```sh
make PLATFORM=rocm
op=$(basename "$PWD")
"./$op"
```

[attention_object.py](attention_object.py) fetches the upstream file into
`$op.hsaco` on gfx942 or `$op.gfx950.hsaco` on gfx950, verifies its SHA-256 digest on every build and embeds its bytes
in the host executable. For offline use copy that file to the operator
directory before building. Keep the [upstream license](https://github.com/ROCm/aiter/blob/3ac62c8c470be1bb19582c351044d36311e043cf/LICENSE)
with the executable and object.

## Measure and archive

Run from the operator directory after a clean build for the selected
`GPUBENCH_ARCH` (`gfx942` or `gfx950`). Follow the
[AMD collection protocol](../../docs/amd_wave_clock.md).

```sh
python3 ../../scripts/collect_tier3.py "$(basename "$PWD")" --output "campaign-$(basename "$PWD")"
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

Use a fresh output directory per chunk. The TSV can be split into disjoint
subsets with the header retained. The hardware baseline uses MI300X at
configured minimum and maximum GFX clocks of 1,680 MHz. Record the clock
settings and ROCm versions with the trace.

```sh
op=$(basename "$PWD")
python3 ../aiter_common/cases.py > cases.tsv
rocprofv3 --kernel-trace --output-format csv \
  --output-directory profile -- "./$op" --sweep cases.tsv --repeats 5 > runs.jsonl
python3 ../aiter_common/collect.py --repeats 5 --plan cases.tsv --stdout runs.jsonl \
  --trace "$(find profile -name '*kernel_trace.csv' -print -quit)" > measurements.jsonl
case "$op" in
  aiter_rope|aiter_silu_and_mul|aiter_per_token_quant|aiter_moe_topk) make extract ;;
esac
```

The collector checks each host case, verification status, vector-add warmup
setting, kernel specialization, launch geometry and dispatch timestamps.
For each case use the median of the five `end_ns - start_ns` values. The
host JSON events are for normal suite runs. Keep the profiled executable,
matching hashes, build revision, license, host log and raw trace. Archive
`.build/$op.hsaco` from the executable for source builds or the original
target-specific file for the two attention benchmarks. If necessary, supply
`LLVM_BIN` to `make extract` to select the ROCm LLVM tools.

## Verification

Every repetition reuses the deterministic input and clears the output.
Set `BENCH_PARAM_vector_add_warmup=true` to enable the optional vector-add
warmer on separate storage before the target. No workload
warmup is performed. For RoPE and SiLU the flat input uses the RMSNorm hash with seed 1,
scaled by four to give multiples of 1/4 from −2 through 2. CPU verification
checks the entire output for at most 4,096 elements, otherwise all columns
of the first, middle and final rows. The absolute tolerance is
`t * (1 + abs(reference))` with 0.002 for FP16 and 0.01 for BF16.

For quantization and MoE routing, [the CPU reference](routing_quant_ref.h)
checks every row of both outputs. The two operator pages give the input
patterns and tolerances.

For attention, [attention_ref.h](attention_ref.h) generates contiguous
logical Q, K and V values with seeds 1, 2 and 3 in steps of 1/8 from −1 to 1.
Every query uses eight heads of dimension 128. The CPU computes scaled
dot-product attention in double precision using a stable softmax. It checks
all heads and dimensions of the first, middle and last prefill queries or
the entire decode output. The tolerance is `0.015 * (1 + abs(reference))`.
The oracle regenerates logical inputs independently of the packed KV cache.
