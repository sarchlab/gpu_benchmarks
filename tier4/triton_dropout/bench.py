import os
import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import bench_timing as bt  # noqa: E402

@triton.jit
def dropout_kernel(
    x_ptr, output_ptr,
    n_elements,
    p,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    random = tl.rand(seed, offsets)
    x_keep = random > p
    output = tl.where(x_keep, x / (1 - p), 0.0)
    tl.store(output_ptr + offsets, output, mask=mask)

DTYPES = {'float16': torch.float16, 'float32': torch.float32, 'float64': torch.float64}
TOL = {'float16': 1e-2, 'float32': 1e-5, 'float64': 1e-12}


def benchmark():
    n = bt.env_param('n', 67108864, int)
    block_size = bt.env_param('block_size', 1024, int)
    p = bt.env_param('p', 0.5, float)
    dtype_str = bt.env_param('dtype', 'float32')
    dtype = DTYPES[dtype_str]
    seed = 42
    print(f"Running dropout with n={n}, block_size={block_size}, p={p}, dtype={dtype_str}", file=sys.stderr)

    x = torch.rand(n, device='cuda', dtype=dtype)
    output = torch.empty_like(x)
    grid = (triton.cdiv(n, block_size),)
    bt.precompile(dropout_kernel, grid, x, output, n, p, seed, BLOCK_SIZE=block_size)

    rec = bt.Recorder({'n': n, 'block_size': block_size, 'p': p, 'dtype': dtype_str})
    rec.run('dropout_kernel', lambda: dropout_kernel[grid](x, output, n, p, seed, BLOCK_SIZE=block_size))

    # every output is 0 (dropped) or x / (1 - p) (kept), and about 1 - p of them are kept
    xs, out = x.cpu().double(), output.cpu().double()
    kept = out != 0
    scaled = xs / (1 - p)
    err = ((out - scaled).abs() / scaled.abs().clamp_min(1e-30))[kept].max().item() if kept.any() else 0.0
    frac = kept.double().mean().item()
    if err > TOL[dtype_str] or abs(frac - (1 - p)) > 0.1:
        sys.exit('verification MISMATCH: kept values off by %.3g, kept fraction %.3f (p=%g)' % (err, frac, p))
    rec.emit()


if __name__ == '__main__':
    benchmark()
