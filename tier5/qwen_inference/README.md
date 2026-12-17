# qwen_inference

Prefill of a miniature **Qwen4-35B-A3B**: one forward pass over the prompt (batch 1) that fills the KV cache and
returns the logits of the last position.

- Architecture: hybrid MoE decoder: gated linear attention layers plus sparse full-attention layers, hyper-connections, per-layer n-gram embedding.
- Source: `Qwen/Qwen4-35B-A3B (text model)`. The model code is the official transformers class `Qwen4MoeForCausalLM`; the released config is
  shrunk and the weights are random, so nothing is downloaded.

Official: 40 layers (3 linear attention : 1 full attention), hidden 2048, 256 experts (8 per token),
expert MLP 512, 4 residual streams, vocab 248320.
Kept: both attention types (every second layer is full attention here, so 2 layers cover both),
hyper-connections, n-gram embedding on the first layer. Shrunk: 2 experts per token, head sizes,
indexer budget, n-gram tables. The vision tower and the MTP layer are left out.
Without the optional `fla` package transformers uses its PyTorch linear attention, which pads the
prompt to a multiple of 64 tokens: seq_len 8 to 64 cost nearly the same there. Do not install `fla`
halfway through a measurement, it switches to other kernels.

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
