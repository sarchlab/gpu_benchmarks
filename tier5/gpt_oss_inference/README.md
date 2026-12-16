# gpt_oss_inference

Prefill of a miniature **gpt-oss-20b**: one forward pass over the prompt (batch 1) that fills the KV cache and
returns the logits of the last position.

- Architecture: MoE decoder: alternating sliding-window and full attention, every MLP a mixture of experts.
- Source: `openai/gpt-oss-20b`. The model code is the official transformers class `GptOssForCausalLM`; the released config is
  shrunk and the weights are random, so nothing is downloaded.

Official: 24 layers, hidden 2880, 64 heads, 8 KV heads, 32 experts (4 per token), expert MLP 2880,
sliding window 128, vocab 201088 (released weights are MXFP4; this runs unquantized).
Kept: sliding/full alternation, expert MLP = hidden. Shrunk: 2 experts per token, window 32.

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
