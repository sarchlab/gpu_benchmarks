# Native LLaMA inference on MI300X and MI355X

[TinyStories](../tinystories_inference/params.json) and
[SmolLM2](../smollm2_inference/params.json) share one C++ HIP runner. Python
prepares the weights and code objects, binds a launch sequence and checks
the outputs. The runner executes the entire sequence on one GPU stream.
It has no model framework, tokenizer or CPU decision inside the timed path.

## Workloads

The only scaling parameter is the nominal model size in parameters. The
fixed dimensions are precision (FP16, BF16, FP8), batch (1, 4, 16, 64)
and prompt length in tokens (16, 64, 256, 1024). The group constraints
exclude prompts longer than the checkpoint's native context. Case IDs in
[cases.py](cases.py) are zero-based shorthands for the full keys.

| Checkpoint | Layers | Model width | FFN width | Q heads | KV heads | Head width | Vocabulary | Context limit | Cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stories260K | 5 | 64 | 172 | 8 | 4 | 8 | 512 | 512 | 36 |
| Stories15M | 6 | 288 | 768 | 6 | 6 | 48 | 32000 | 256 | 36 |
| Stories42M | 8 | 512 | 1376 | 8 | 8 | 64 | 32000 | 1024 | 48 |
| Stories110M | 12 | 768 | 2048 | 12 | 12 | 64 | 32000 | 1024 | 48 |
| SmolLM2-135M | 30 | 576 | 1536 | 9 | 3 | 64 | 49152 | 8192 | 48 |
| SmolLM2-360M | 32 | 960 | 2560 | 15 | 5 | 64 | 49152 | 8192 | 48 |

The first token comes from the final prompt position. Each subsequent
decode consumes the previous GPU argmax directly. Ties select the lowest
vocabulary index. EOS never terminates a run. The output length is
`min(8, context_limit - context + 1)`. The 36 cases at the exact limit
therefore emit one token. The other 228 execute seven decode steps.
All layers retain contiguous keys and values for the entire sample in
[layer, K or V, batch, capacity, KV head, head element] order. Capacity is
the prompt length plus the number of decode steps. A new prefill overwrites
the prompt positions and each decode writes its new position before use.

[weights.py](weights.py) pins and checks the files from
[Karpathy TinyLlamas](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add),
[llama2.c](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb),
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
and [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49).
Use the base SmolLM2 models. Each prompt begins with the tokenizer's BOS
followed by a contiguous excerpt from the repeated [input text](prompts.txt).
Batch element i starts at token 13i of that text. Cases with the same
vocabulary and batch share prompt prefixes. Keep downloaded files, packed
weights and tokenized prompts in your local cache and follow upstream terms.

The model uses tied embeddings, RMSNorm with epsilon 1e-5, causal grouped
query attention, rotary positions and SwiGLU. The QKV and gate/up projection
rows are concatenated during packing. SmolLM2 split-half rotary pairs become
adjacent via a Q/K row permutation. Rotary bases are 10,000 for TinyStories
and 100,000 for SmolLM2.

- FP16 and BF16 use the corresponding storage type, with FP32 GEMM accumulation.
  The larger five models use workspace-free hipBLASLt NT projections.
  Stories260K uses a single masked Triton projection implementation across
  all its projections, including its uneven 172-wide FFN.
- FP8 applies to all linear projections, including the tied output head.
  Weights are prequantized per output channel. Each invocation quantizes
  activations per token on the GPU, inside the measured sequence. Both use
  E4M3 FNUZ with FP32 scale `max(absmax, 1e-12) / 240` on gfx942.
  On gfx950 use E4M3 OCP and divide by 448. A Triton projection
  multiplies the FP32 dot product by both scales and stores BF16. Embeddings,
  residuals, keys, values, attention inputs and outputs and logits use BF16.
- RMSNorm uses the same pinned AITER OPUS vectorized kernel as
  [Tier 3](../../tier3/aiter_rmsnorm/). Triton implements the remaining
  operations including masked online attention and greedy selection.
  The CPU oracle uses direct causal softmax. Rounding of intermediate
  probability tiles, reductions and fused arithmetic can differ on hardware.

## Prepare a bundle

Use Linux, Python 3.10 or later and a clean source checkout. Choose a new
bundle directory outside the repository. The full input packs occupy about
3.4 GiB in addition to the upstream download cache. Pass the same
`--ids` selection to the input, compiler and plan commands for a subset.
For an initial FP16 pilot use `--ids 0`. The pilot needs no Lt selection.

```sh
cd tier5/llama_common
export GPUBENCH_ARCH=gfx942  # gfx950 on MI355X
export BUNDLE="$HOME/llama-$GPUBENCH_ARCH"
python3 -m pip install -r requirements.txt
python3 weights.py --bundle "$BUNDLE"
python3 cases.py > /tmp/llama-cases.jsonl
```

Keep that architecture setting through weight packing, compilation,
selection, planning, verification and measurement. Use separate bundle
directories. Preserve the JSON sidecars with the weight packs. Legacy
sidecars and plans without an architecture belong to gfx942.

Compile the operators once on a Linux build host. The tested
cross-compiler setup uses hipcc from ROCm 7.2.4, fbtriton 3.7.4, CPU PyTorch,
msgpack, pyelftools and zstandard. Only one Triton distribution should
be on the import path. The build fetches the pinned AITER headers via
the Tier 3 helper. Keep the generated images and compiler version record.

```sh
python3 compile_ops.py --bundle "$BUNDLE"
```

Existing v1.4 gfx942 plans can be replayed directly with matching inputs.
Before regenerating plans for an older FP8 bundle, rerun `compile_ops.py`
as above. The FP8 operator signature now records the target format.

For a nonempty `shapes.txt`, run the following selection step on the target GPU
with matching hipBLASLt, hipcc and ROCprofiler SDK development files
and Python zstandard and pyelftools. The selector subscribes to HIP module-launch
notifications only for the selection process. It verifies and replaces
the known matrix and synchronization pointers in each launch. The
selector records the matrix shapes, native symbols, launch dimensions
and scalar arguments. An unrecognized ABI fails selection. The full
sweep needs 392 distinct Lt shapes. Each shape reports its launch count,
packed argument length and kernel prefix on standard error. The selector
continues after a failed shape and exits unsuccessfully if any shape failed.
Do not use an incomplete selection. No API tracing runs during measurement.
If unpacking on another machine, use `lt.py --from-tsv --bundle "$BUNDLE"
--library <target-library-directory>` with the unmodified `lt.tsv`
and `shapes.txt` saved from the selector and the identical ROCm installation.

```sh
python3 lt.py --bundle "$BUNDLE"
python3 plan.py --bundle "$BUNDLE" --revision "$(git rev-parse HEAD)"
```

The portable plans in `plans/<id>.json` identify ELF images by SHA-256
in `images/`, thread grids and workgroups, dynamic LDS, little-endian
kernel arguments and pointer relocations by buffer name and byte offset.
Only weights and prompt buffers are file-backed. All other buffers are
allocated at run time. No intermediate tensors are recorded. To provision
another host, copy the trusted plans and images, then rerun `weights.py`
for the selected cases at the same source revision. Never commit or
publish weight packs with the executable bundle.

## Collect and check

Use a fresh output directory and a matching source checkout. The target
needs hipcc, NumPy, ml_dtypes and the
[AMD wave-clock dependencies](../../docs/amd_wave_clock.md#running). Configure and verify all eight
XCD clock limits before and after a calibration sweep and save the actual
device identity and software versions alongside the raw traces.

```sh
amd-smi set -L sclk max 1680
amd-smi set -L sclk min 1680
amd-smi metric --clock > before.clock
python3 collect.py --bundle "$BUNDLE" --output results --repeats 5
amd-smi metric --clock > after.clock
python3 reference.py --bundle "$BUNDLE" --ids 0 12 24
```

Use `--ids 0 3 12 15 24` for a short pilot with FP16/BF16 batches 1 and 4
and FP8 batch 1. Both timers run one complete generation in a fresh process
for each configuration and repetition. `--chunk` controls how many
configurations to collect before flushing the output. The
`--vector-add-warmup` flag and the direct `BENCH_PARAM_vector_add_warmup`
setting accept only literal `true` or `false` (default). When enabled,
the warmer runs before generation. There is no target warmup. The host
checks every logit for finiteness and each row for variation, recomputes
all argmax decisions and requires repeated token IDs and maxima to agree.
It cannot detect a consistent error earlier in the model by itself. Use
[reference.py](reference.py) to cross-check the token IDs and scores for
one specified sequence (`--sequence`, default 0) with independent CPU
math. For a mismatch, `--trace` reports per-stage samples. An early token
difference changes later model inputs.

The collector records the plan and launcher source hashes in `run.json`.
Within a sample, dispatch IDs give submission order. Five repetitions
produce a median `duration_ns` at each physical launch position. The
collector checks the plan's source object, symbol and geometry and keeps
the clocked object identity per launch in `measurements.jsonl`. Warmers,
markers and gaps are excluded from the generation sequence. Preserve the
`trace-*/` directories and all images, JSON and index files under
`objects/` or the directory selected by `GPUBENCH_CLOCK_OBJECTS`. Keep
`expected/<id>.json` for the hardware tokens and maximum scores in
step-major order. Store weights privately under their upstream terms.

For the legacy profiler, set `GPUBENCH_TIMER=rocprofv3` and create a separate
output directory. Only that protocol records launch timestamps and optional
warmer gaps. Adjacent start timestamps can invert on the same queue.

For gpubench set `LLAMA_BUNDLE` to the absolute bundle path. Each
single-case entry invokes its own kernel trace and reports the sum in
milliseconds under `generate`. Unprovisioned runs skip both benchmarks.
Run the CPU-only manifest, graph and trace checks from the repository
root with `go test ./cmd/gpubench` and `python3 tests/llama_trace.py`.
