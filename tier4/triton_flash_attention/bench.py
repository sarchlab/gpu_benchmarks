import os
import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import bench_timing as bt  # noqa: E402
import math

@triton.jit
def flash_attention_fwd(
    Q, K, V, O,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_ob, stride_oh, stride_os, stride_od,
    H, S,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H
    off_h = off_bh % H

    # Offset base pointers for this batch/head
    Q += off_b * stride_qb + off_h * stride_qh
    K += off_b * stride_kb + off_h * stride_kh
    V += off_b * stride_vb + off_h * stride_vh
    O += off_b * stride_ob + off_h * stride_oh

    # Block offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)

    # Load Q block: (BLOCK_M, BLOCK_D)
    q = tl.load(Q + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd)

    # Initialize online softmax accumulators
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float('inf')
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    # Iterate over K/V blocks
    for start_n in range(0, S, BLOCK_N):
        cur_n = start_n + offs_n

        # Load K^T: (BLOCK_D, BLOCK_N) — transposed for Q @ K^T
        k = tl.load(K + offs_d[:, None] * stride_kd + cur_n[None, :] * stride_ks)

        # Compute attention scores: S = Q @ K^T * scale
        qk = tl.dot(q, k) * sm_scale

        # Online softmax: update running max and sum
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # Load V block: (BLOCK_N, BLOCK_D)
        v = tl.load(V + cur_n[:, None] * stride_vs + offs_d[None, :] * stride_vd)

        # Update output accumulator: rescale old + add new
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new

    # Final normalization
    acc = acc / l_i[:, None]

    # Store output
    tl.store(O + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
             acc.to(tl.float16))

def benchmark():
    s = bt.env_param('s', 1024, int)
    b = bt.env_param('b', 2, int)
    h = bt.env_param('h', 16, int)
    d = bt.env_param('d', 64, int)
    block_m = bt.env_param('block_m', 128, int)
    block_n = bt.env_param('block_n', 64, int)
    if s % block_m or s % block_n:
        # the kernel has no bounds masks: rows past s would be read and written out of bounds
        sys.exit('s=%d must be a multiple of block_m=%d and block_n=%d' % (s, block_m, block_n))
    BLOCK_D = d
    sm_scale = 1.0 / math.sqrt(d)
    print(f"Running flash_attention with b={b}, h={h}, s={s}, d={d}, block_m={block_m}, block_n={block_n}",
          file=sys.stderr)

    Q = torch.randn((b, h, s, d), device='cuda', dtype=torch.float16)
    K = torch.randn((b, h, s, d), device='cuda', dtype=torch.float16)
    V = torch.randn((b, h, s, d), device='cuda', dtype=torch.float16)
    O = torch.empty_like(Q)
    grid = (triton.cdiv(s, block_m), b * h)
    args = (Q, K, V, O,
            Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
            K.stride(0), K.stride(1), K.stride(2), K.stride(3),
            V.stride(0), V.stride(1), V.stride(2), V.stride(3),
            O.stride(0), O.stride(1), O.stride(2), O.stride(3),
            h, s, sm_scale)
    kw = dict(BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=BLOCK_D)
    bt.precompile(flash_attention_fwd, grid, *args, **kw)

    rec = bt.Recorder({'s': s, 'b': b, 'h': h, 'd': d, 'block_m': block_m, 'block_n': block_n})
    rec.run('flash_attention_fwd', lambda: flash_attention_fwd[grid](*args, **kw))

    # fp32 reference on the host, one (batch, head) at a time; the kernel rounds P to fp16
    q, k, v, o = (t.cpu().float() for t in (Q, K, V, O))
    err = 0.0
    for i in range(b):
        for j in range(h):
            p = torch.softmax((q[i, j] @ k[i, j].T) * sm_scale, dim=-1)
            err = max(err, (o[i, j] - p @ v[i, j]).abs().max().item())
    if err > 2e-2:
        sys.exit('verification MISMATCH: max abs error %.3g' % err)
    rec.emit()


if __name__ == '__main__':
    benchmark()
