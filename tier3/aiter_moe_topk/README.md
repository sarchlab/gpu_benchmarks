# AITER MoE top-2 routing

A single [AITER softmax gating launch](https://github.com/ROCm/aiter/blob/3ac62c8c470be1bb19582c351044d36311e043cf/csrc/include/topk_gating_kernels.cuh)
selects two experts per token and renormalizes their weights. Inputs are
contiguous BF16 router logits without correction bias or shared experts.
There is no dispatch to expert networks. The [sweep](params.json) uses 12
powers of two from 1 to 2,048 rows with 8 or 64 experts. Set
`BENCH_PARAM_rows` and `BENCH_PARAM_experts` for one case.

The default dispatcher uses one wave64 per workgroup. With fewer than
1,024 rows one wave handles a single token. At larger sizes one wave
handles eight tokens for eight experts or 16 tokens for 64 experts.

For row r and expert e among E experts, the input logit is
`((13*e + 7*r) % E - E/2) * (1 + r % 3) / 16`. This gives each row a
unique ordering without ties. The CPU verifies both INT32 expert indices
in descending score order and both FP32 weights for every row. It uses a
double-precision softmax over the selected pair with absolute tolerance
1e-5.

[Build, verify and collect kernel traces](../aiter_common/).
