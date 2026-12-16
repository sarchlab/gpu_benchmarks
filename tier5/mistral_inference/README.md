# mistral_inference

Prefill of a miniature **Ministral 3**: one forward pass over the prompt (batch 1) that fills the KV cache and
returns the logits of the last position.

- Architecture: dense decoder: grouped-query attention, SwiGLU MLP, yarn rope, tied embeddings.
- Source: `mistralai/Ministral-3-3B-Instruct-2512 (text model)`. The model code is the official transformers class `Ministral3ForCausalLM`; the released config is
  shrunk and the weights are random, so nothing is downloaded.

Official: 26 layers, hidden 3072, 32 heads, 8 KV heads, MLP 9216 (3x), vocab 131072.
Kept: 4 heads per KV head, MLP ratio 3, yarn rope scaling, tied embeddings.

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
