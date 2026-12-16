# glm_inference

Prefill of a miniature **GLM-5.3**: one forward pass over the prompt (batch 1) that fills the KV cache and
returns the logits of the last position.

- Architecture: MoE decoder: multi-head latent attention with DeepSeek sparse attention.
- Source: `zai-org/GLM-5.3`. The model code is the official transformers class `GlmMoeDsaForCausalLM`; the released config is
  shrunk and the weights are random, so nothing is downloaded.

Official: 78 layers (3 dense, then MoE), hidden 6144, 64 heads, 256 experts (8 per token) + 1 shared,
expert MLP 2048, index top-k 2048, vocab 154880.
Kept: latent attention, one dense layer followed by MoE layers, shared expert, an indexer on every
layer. Shrunk: 2 experts per token, latent ranks, index top-k 16. The MTP layer is left out.

## Parameters

Scaling: `seq_len` (8 to 128). Others: `num_hidden_layers`, `hidden_size`, `vocab_size`, `num_experts`, `dtype`,
`vector_add_warmup`. See `params.json`.

## Run

Needs PyTorch >= 2.6 and transformers >= 5.27.

```
BENCH_PARAM_seq_len=32 python3 bench.py
```

The forward runs exactly once per process and is reported as one record named `forward` that covers
all its kernels. Output: JSON lines, see `docs/output_protocol.md`.
