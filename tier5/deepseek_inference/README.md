# deepseek_inference

Prefill of a miniature **DeepSeek-V4-Flash**: one forward pass over the prompt (batch 1) that fills the KV cache and
returns the logits of the last position.

- Architecture: MoE decoder: compressed sparse attention and heavily compressed attention, manifold-constrained hyper-connections.
- Source: `deepseek-ai/DeepSeek-V4-Flash`. The model code is the official transformers class `DeepseekV4ForCausalLM`; the released config is
  shrunk and the weights are random, so nothing is downloaded.

Official: 43 layers, hidden 4096, 64 heads of 512, 256 experts (6 per token) + 1 shared, expert MLP
2048, compression 4 (sparse) and 128 (heavy), index top-k 512, window 128, vocab 129280.
Kept: the two attention types alternate, 4 residual streams with 20 Sinkhorn iterations, shared
expert. Shrunk: 2 experts per token, heavy compression 8, index top-k 4, window 32. The hash-routed
bootstrap layers and the MTP layer are left out.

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
