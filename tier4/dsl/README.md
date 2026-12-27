# Native kernel DSL comparison on MI300X and MI355X

This ROCm-only sweep builds original wave64 kernels offline. Both the GPU
runner and MGPUSim can load the same device image and packed arguments. The
older standalone Triton benchmarks retain their own CLI and workload choices.

## Workload identities

`python3 cases.py` emits 2,692 JSONL cases. A zero-based ID is shorthand for
the full operation, DSL, scaling size and fixed parameters in this revision.
The single [manifest](params.json) uses 0 and `-` for inapplicable axes.
Only combinations in its sweep groups are valid.

| Operation | Size axis | DSLs | Cases |
| --- | --- | --- | ---: |
| vector_add | elements | Triton, FlyDSL | 256 |
| reduction | elements | Triton, FlyDSL | 256 |
| rmsnorm | rows | Triton, FlyDSL | 192 |
| softmax | columns | Triton, FlyDSL | 144 |
| dropout | elements | Triton | 128 |
| gemm | M | Triton, TLX, FlyDSL | 288 |
| fp8_gemm | M | Triton, FlyDSL | 196 |
| pipeline_gemm | square dimension | Triton, TLX | 288 |
| split_k | K | Triton | 192 |
| moe | tokens | Triton | 240 |
| attention_forward | sequence length | Triton | 160 |
| attention_backward | sequence length | Triton | 160 |
| paged_decode | KV length | Triton | 192 |

- Reduction repeats block reduction on FP32 partials to one result. RMSNorm
  uses epsilon 1e-5. Inverted dropout uses a deterministic counter hash.
- GEMM uses a row-major logical NT layout, FP32 accumulation and unscaled
  inputs. The compiler specializes aligned GEMM dimensions and reduction
lengths divisible by 16. Later reduction passes can have shorter lengths.
These fixed schedules are not the automatically tuned JIT defaults.
All 98 Tier 3 hipBLASLt FP8 shapes are repeated in each FP8 DSL
with FP16 output. Use E4M3 FNUZ inputs on gfx942 and E4M3 OCP on gfx950.
  FlyDSL uses a direct MFMA
  implementation. All are fixed kernels without autotuning.
- Pipelined GEMM varies explicit register prefetch (Triton) or an explicit
  LDS ring (TLX). The offline check rejects identical compiled instruction
  sections at different depths for a given configuration. Split-K uses
  relaxed FP32 atomic adds for every partition count, including one.
- MoE measures expert GEMM with precomputed routes and grouped outputs.
  The skewed schedule sends three of every four tokens to a fixed expert
  group and balances the others. Persistent mode strides over the tile list
  using up to 304 groups. Small grids can execute one tile per group in
  both modes.
- Attention uses eight heads. Backward includes forward recomputation inside
  dQ and a second dK/dV dispatch. Paged decode uses 32 query heads of width
  128 and one shared, bounded KV pool with max(batch, pages per request)
  pages. Each sequence has a different first page and visits pages at
  stride five modulo pool size. This measures page reuse across requests.

## Compile without a GPU

From this directory on Linux, use Python 3.10, ROCm 7.2.4, fbtriton 3.7.4
for both Triton and TLX, FlyDSL 0.5.5, CPU PyTorch, msgpack, pyelftools,
NumPy and ml_dtypes. Use a clean checkout, with no conflicting Triton
distribution on the import path. [TLX](https://github.com/facebookexperimental/triton)
and [FlyDSL](https://github.com/ROCm/FlyDSL) are compiler dependencies.
The device kernels in this folder are authored here using their APIs.

```sh
export GPUBENCH_ARCH=gfx942  # gfx950 on MI355X
export FLYDSL_GPU_ARCH="$GPUBENCH_ARCH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 compile_case.py --revision "$(git rev-parse HEAD)" --output bundle
python3 bundle.py bundle --jobs 4
```

The compile-only step emits plans and SHA-256 named images. The second
step computes independent CPU samples and checks all device images.
Keep `bundle/{index.json,catalog,images}` together. Load only trusted
bundles. Hashes detect accidental changes and do not authenticate the
publisher. Build in a fresh directory for each revision and architecture. Set
`GPUBENCH_ARCH` to the same value when compiling, sealing, running and
exporting. `FLYDSL_GPU_ARCH` must match it.

## Run on one GPU

Use a matching source checkout, hipcc, NumPy, ml_dtypes and the
[AMD wave-clock dependencies](../../docs/amd_wave_clock.md#running). No DSL compiler or PyTorch is required on this host. Save
device identity and versions. Configure and check clock limits on all
eight XCDs before and after collection.

```sh
amd-smi set -L sclk max 1680
amd-smi set -L sclk min 1680
amd-smi metric --clock > before.clock
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 collect.py --bundle bundle --output results --repeats 5
amd-smi metric --clock > after.clock
```

Use `--op vector_add`, `--dsl tlx` or `--ids 0 64` for smaller selections.
`--chunk 4` reports progress every four configurations. Each configuration
runs in a fresh process for each repetition with either timer. Repeat the
command to resume completed configurations in the same output directory.
Use one writer per directory. Different versions, bundles or repeat counts
require separate directories. For a single gpubench case, set `DSL_BUNDLE`
to the absolute bundle path. Ordinary single-case runs invoke rocprofv3.
Calibration uses the selected timer and rebuilds the launcher per case. Use it for spot checks. For the
complete sweep use `collect.py`. Unfiltered ROCm runs and dispatches skip
this suite when `DSL_BUNDLE` is unset.

Each sample resets output and workspace, then dispatches the target
sequence exactly once. The `--vector-add-warmup` flag and the direct
`BENCH_PARAM_vector_add_warmup` setting accept only literal `true` or
`false` (default). When enabled, the warmer runs between reset and
dispatch. Each process recreates the same inputs. There are no target warmups.
The runner
checks all output elements for finiteness and up to 64 distributed
positions per output against independent CPU calculations on every
repetition. Sampling can miss local errors. Matrices use the Tier 3
deterministic value hash with seeds 1 and 2. Explicit tables are stored
as little-endian int32 data in the catalog.

The collector checks dispatch order, device, geometry, kernel identity,
warmup and verification status. The default five repetitions produce a
`duration_ns` median at each physical launch position. `measurements.jsonl`
pairs that median with the case ID, launch ordinal and replay identity.
Archive this file, the raw traces and the entire `objects/` directory, including
its image, metadata and index files. If `GPUBENCH_CLOCK_OBJECTS` is set,
archive that directory instead. Keep the original bundle with the results.
The sum of launch medians excludes gaps and can double-count overlapping work.

For historical profiler measurements set `GPUBENCH_TIMER=rocprofv3` and use
a new output directory. In that mode the records include per-repetition
timestamps and optional warmer gaps.

Run CPU-only protocol tests from the repository root with
`python3 tests/dsl_trace.py` and `go test ./cmd/gpubench`.

### Precision of the backward reference

The oracle starts from independent FP32 math. In BF16 dK, cancellation can
make the error from narrowing the forward probability and the score gradient
larger than the output error budget. For every sampled dK element the oracle
also computes the BF16 contraction independently. It applies the cumulative
row maximum per 64 keys, rounds the unnormalized probabilities to BF16 and
rescales each block to the final maximum. It contracts these weights with
dP to obtain delta, then narrows dS before computing dK. The rounded result
replaces the FP32 target only when it falls outside the original FP32 error
budget. This decision uses only the input values. Sample positions and
tolerances are unchanged. Run `python3 tests/dsl_oracle.py` from the root
with NumPy and ml_dtypes to compare against a direct online recurrence.
