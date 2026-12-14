import os
import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import bench_timing as bt  # noqa: E402

@triton.jit
def softmax_kernel(
    output_ptr, input_ptr,
    input_row_stride, output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    mask = col_offsets < n_cols

    row = tl.load(input_ptrs, mask=mask, other=-float('inf'))

    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator

    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask=mask)

DTYPES = {'float16': torch.float16, 'float32': torch.float32, 'float64': torch.float64}
TOL = {'float16': 1e-2, 'float32': 1e-5, 'float64': 1e-12}


def benchmark():
    n = bt.env_param('n', 4096, int)
    m = bt.env_param('m', 4096, int)
    num_warps = bt.env_param('num_warps', 4, int)
    dtype_str = bt.env_param('dtype', 'float32')
    dtype = DTYPES[dtype_str]
    BLOCK_SIZE = triton.next_power_of_2(n)
    print(f"Running triton_softmax with m={m}, n={n}, dtype={dtype_str}, num_warps={num_warps}", file=sys.stderr)

    x = torch.rand((m, n), device='cuda', dtype=dtype)
    y = torch.empty_like(x)
    grid = (m,)
    bt.precompile(softmax_kernel, grid, y, x, x.stride(0), y.stride(0), n,
                  BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)

    rec = bt.Recorder({'n': n, 'm': m, 'dtype': dtype_str, 'num_warps': num_warps})
    rec.run('softmax_kernel', lambda: softmax_kernel[grid](y, x, x.stride(0), y.stride(0), n,
                                                           BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps))

    ref = torch.softmax(x.cpu().double(), dim=1)
    err = ((y.cpu().double() - ref).abs() / ref.abs().clamp_min(1e-30)).max().item()
    if err > 100 * TOL[dtype_str]:
        sys.exit('verification MISMATCH: max relative error %.3g' % err)
    rec.emit()


if __name__ == '__main__':
    benchmark()
