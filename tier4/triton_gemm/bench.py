import os
import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import bench_timing as bt  # noqa: E402

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = accumulator.to(tl.float32)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

def benchmark():
    m = bt.env_param('m', 4096, int)
    block_m = bt.env_param('block_m', 128, int)
    block_n = bt.env_param('block_n', 256, int)
    block_k = bt.env_param('block_k', 32, int)
    group_size_m = bt.env_param('group_size_m', 8, int)
    M_dim, N_dim, K_dim = m, m, m          # square matrices: M = N = K
    print(f"Running triton_gemm with m={m}, block_m={block_m}, block_n={block_n}, block_k={block_k}, "
          f"group_size_m={group_size_m}", file=sys.stderr)

    a = torch.rand((M_dim, K_dim), device='cuda', dtype=torch.float32)
    b = torch.rand((K_dim, N_dim), device='cuda', dtype=torch.float32)
    c = torch.empty((M_dim, N_dim), device='cuda', dtype=torch.float32)
    grid = (triton.cdiv(M_dim, block_m) * triton.cdiv(N_dim, block_n),)
    args = (a, b, c, M_dim, N_dim, K_dim, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            c.stride(0), c.stride(1))
    kw = dict(BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_SIZE_M=group_size_m)
    bt.precompile(matmul_kernel, grid, *args, **kw)

    rec = bt.Recorder({'m': m, 'block_m': block_m, 'block_n': block_n, 'block_k': block_k,
                       'group_size_m': group_size_m})
    rec.run('matmul_kernel', lambda: matmul_kernel[grid](*args, **kw))

    # tl.dot on fp32 inputs uses TF32 tensor cores (10-bit mantissa); inputs are in [0, 1),
    # so the sums have no cancellation and a relative bound is meaningful
    ref = a.cpu().double() @ b.cpu().double()
    err = ((c.cpu().double() - ref).abs() / ref.abs().clamp_min(1e-30)).max().item()
    if err > 5e-3:
        sys.exit('verification MISMATCH: max relative error %.3g' % err)
    rec.emit()


if __name__ == '__main__':
    benchmark()
