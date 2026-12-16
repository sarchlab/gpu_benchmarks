# llama_inference

Prefill of a miniature **Llama 3.1**: one forward pass over the prompt (batch 1) that fills the KV cache and
returns the logits of the last position.

- Architecture: dense decoder: grouped-query attention, SwiGLU MLP, RMSNorm.
- Source: `meta-llama/Llama-3.1-8B`. The model code is the official transformers class `LlamaForCausalLM`; the released config is
  shrunk and the weights are random, so nothing is downloaded.

Official: 32 layers, hidden 4096, 32 heads, 8 KV heads, MLP 14336 (3.5x), vocab 128256.
Kept: 4 heads per KV head, MLP ratio 3.5, llama3 rope scaling.

## Parameters

Scaling: `seq_len` (8 to 128). Others: `num_hidden_layers`, `hidden_size`, `vocab_size`, `dtype`,
`vector_add_warmup`. See `params.json`.

## Run

Needs PyTorch >= 2.6 and transformers >= 5.27.

```
BENCH_PARAM_seq_len=32 python3 bench.py
```

The forward runs exactly once per process and is reported as one record named `forward` that covers
all its kernels. Output: JSON lines, see `docs/output_protocol.md`.
