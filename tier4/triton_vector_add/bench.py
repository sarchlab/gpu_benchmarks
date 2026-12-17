import os
import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import bench_timing as bt  # noqa: E402

@triton.jit
def vector_add_kernel(
    a_ptr, b_ptr, c_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    c = a + b
    tl.store(c_ptr + offsets, c, mask=mask)

DTYPES = {'float16': torch.float16, 'float32': torch.float32, 'float64': torch.float64}
TOL = {'float16': 1e-2, 'float32': 1e-5, 'float64': 1e-12}


def benchmark():
    n = bt.env_param('n', 67108864, int)
    block_size = bt.env_param('block_size', 1024, int)
    num_warps = bt.env_param('num_warps', 4, int)
    dtype_str = bt.env_param('dtype', 'float32')
    dtype = DTYPES[dtype_str]
    print(f"Running vector_add with n={n}, block_size={block_size}, dtype={dtype_str}, num_warps={num_warps}",
          file=sys.stderr)

    a = torch.rand(n, device='cuda', dtype=dtype)
    b = torch.rand(n, device='cuda', dtype=dtype)
    c = torch.empty(n, device='cuda', dtype=dtype)
    grid = (triton.cdiv(n, block_size),)
    bt.precompile(vector_add_kernel, grid, a, b, c, n, BLOCK_SIZE=block_size, num_warps=num_warps)

    rec = bt.Recorder({'n': n, 'block_size': block_size, 'dtype': dtype_str, 'num_warps': num_warps})
    rec.run('vector_add_kernel',
            lambda: vector_add_kernel[grid](a, b, c, n, BLOCK_SIZE=block_size, num_warps=num_warps))

    ref = a.cpu().double() + b.cpu().double()
    err = ((c.cpu().double() - ref).abs() / ref.abs().clamp_min(1e-30)).max().item()
    if err > TOL[dtype_str]:
        sys.exit('verification MISMATCH: max relative error %.3g' % err)
    rec.emit()


if __name__ == '__main__':
    benchmark()
