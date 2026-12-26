# AITER paged attention

Each run decodes one BF16 query per sequence. Eight query heads share
one KV head, all with dimension 128. The 48 [configurations](params.json)
cross 24 context lengths (1–2,048 tokens) with batch sizes 1 and 4.
Set `BENCH_PARAM_context` and `BENCH_PARAM_batch` for one case.

All sequences in a batch have the same length. Each page holds 16 tokens.
Logical page p of sequence b maps to physical page
`(ceil(context / 16) - 1 - p) * batch + b`. The last page has zero padding
outside the context. Within a page K uses `[16, 16, 8]` ordered by dimension
group, token and dimension offset. V uses `[2, 128, 8]` ordered by token
group, dimension and token offset. The [AITER launch](https://github.com/ROCm/aiter/blob/3ac62c8c470be1bb19582c351044d36311e043cf/csrc/py_itfs_cu/asm_pa.cu)
uses one block of 256 threads per sequence. The target is
`hsa/gfx942/pa/pa_bf16_noquant_gqa8_1tg_4w.co` or its counterpart under
`hsa/gfx950/pa/`. The two images have separate pinned hashes.

[Build, verify and collect kernel traces](../aiter_common/#build-flashattention-and-paged-attention).
