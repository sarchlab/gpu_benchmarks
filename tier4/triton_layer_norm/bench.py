import os
import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import bench_timing as bt  # noqa: E402

@triton.jit
def layer_norm_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    N,
    eps,
    stride,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    x_ptr = x_ptr + row * stride
    y_ptr = y_ptr + row * stride

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < N

    x = tl.load(x_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + col_offsets, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = (x_centered * rstd) * w + b
    tl.store(y_ptr + col_offsets, y, mask=mask)

DTYPES = {'float16': torch.float16, 'float32': torch.float32, 'float64': torch.float64}
TOL = {'float16': 1e-2, 'float32': 1e-5, 'float64': 1e-12}


def benchmark():
    n = bt.env_param('n', 4096, int)
    m = bt.env_param('m', 4096, int)
    eps = bt.env_param('eps', 1e-5, float)
    dtype_str = bt.env_param('dtype', 'float32')
    dtype = DTYPES[dtype_str]
    BLOCK_SIZE = triton.next_power_of_2(n)
    print(f"Running layer_norm with m={m}, n={n}, eps={eps}, dtype={dtype_str}", file=sys.stderr)

    x = torch.rand((m, n), device='cuda', dtype=dtype)
    weight = torch.ones(n, device='cuda', dtype=dtype)
    bias = torch.zeros(n, device='cuda', dtype=dtype)
    y = torch.empty_like(x)
    grid = (m,)
    bt.precompile(layer_norm_kernel, grid, x, weight, bias, y, n, eps, x.stride(0), BLOCK_SIZE=BLOCK_SIZE)

    rec = bt.Recorder({'n': n, 'm': m, 'eps': eps, 'dtype': dtype_str})
    rec.run('layer_norm_kernel',
            lambda: layer_norm_kernel[grid](x, weight, bias, y, n, eps, x.stride(0), BLOCK_SIZE=BLOCK_SIZE))

    xs = x.cpu().double()
    ref = torch.nn.functional.layer_norm(xs, (n,), eps=eps)      # weight 1, bias 0
    err = (y.cpu().double() - ref).abs().max().item()
    if err > 100 * TOL[dtype_str]:                                # outputs are O(1)
        sys.exit('verification MISMATCH: max abs error %.3g' % err)
    rec.emit()


if __name__ == '__main__':
    benchmark()
