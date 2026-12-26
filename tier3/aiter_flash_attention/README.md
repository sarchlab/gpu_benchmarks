# AITER FlashAttention

Each run executes a single BF16 causal prefill for one sequence, without
dropout or log-sum-exp output. The 36 [configurations](params.json) cross
18 sequence lengths (16–512 tokens) with one shared KV head or eight KV
heads. Set `BENCH_PARAM_tokens` and `BENCH_PARAM_kv_heads` for one case.

Q and output have shape `[tokens, 8, 128]` while K and V have shape
`[tokens, kv_heads, 128]`. Each query attends through its own token.
The MI300 [AITER launch](https://github.com/ROCm/aiter/blob/3ac62c8c470be1bb19582c351044d36311e043cf/csrc/cpp_itfs/mha_fwd.cu)
uses one block of 512 threads per query head for this sweep. The target is
`hsa/gfx942/fmha_v3_fwd/MI300/fwd_hd128_bf16_causal_rtne.co`.
The gfx950 image is `hsa/gfx950/fmha_v3_fwd/fwd_hd128_bf16_causal.co`.
Its hardware behavior still needs MI355X validation.

[Build, verify and collect kernel traces](../aiter_common/#build-flashattention-and-paged-attention).
