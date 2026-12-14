# AITER SiLU and multiply

This workload calls the [AITER silu_and_mul entry point](https://github.com/ROCm/aiter/blob/3ac62c8c470be1bb19582c351044d36311e043cf/csrc/kernels/activation_kernels.cu)
with a zero limit, disabling clipping. A contiguous `[rows, 2 * width]`
input packs the gate vector followed by the up vector in each row.
The output has shape `[rows, width]` and contains
`(gate / (1 + exp(-gate))) * up` elementwise.

[Parameters](params.json) vary `rows` from 1 through 2,048, with output
widths of 4,096 or 11,008 and FP16 or BF16 data. AITER uses one
512-thread block per row and eight values per vector. Set
`BENCH_PARAM_width` to choose the output width in a single invocation.

[Build, collect kernel traces and extract the original code object](../aiter_common/).
