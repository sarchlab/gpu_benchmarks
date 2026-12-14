# AITER cached RoPE

This workload uses the same
[AITER dispatch](https://github.com/ROCm/aiter/blob/3ac62c8c470be1bb19582c351044d36311e043cf/csrc/kernels/rope/general_1c_cached_positions_fwd_kernels.cu)
as the contiguous one-channel cached-positions forward operation. It calls
the upstream launch template directly with NEOX rotation and shared
frequencies for both halves. Input and output are distinct contiguous
`[rows, 1, heads, 128]` tensors. Positions are sequential int32 indices.
The cosine and sine caches contain FP32 values of shape `[rows, 64]`.
For row r and index j in 0…63, rotate channels j and j+64 through
`r * 10000^(-j/64)` radians in each head.

[Parameters](params.json) vary `rows` from 1 through 2,048, with 8 or 32
heads and FP16 or BF16 data. AITER selects one pair per lane for these
MI300X sizes. A 256-thread block processes up to four rows. Set
`BENCH_PARAM_heads` to choose the number of heads in a single invocation.

[Build, collect kernel traces and extract the original code object](../aiter_common/).
