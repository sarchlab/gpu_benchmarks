"""A gfx942 TLX GEMM. Explicit global to VGPR to LDS ring, one consumer per slot."""
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit
def _stage(A, B, a_ring, b_ring, slot, rows, cols, k, step):
    idx = step * 32 + tl.arange(0, 32)
    a = tl.load(A + rows[:, None] * k + idx[None, :])
    b = tl.load(B + cols[None, :] * k + idx[:, None])
    tlx.local_store(tlx.local_view(a_ring, slot), a)
    tlx.local_store(tlx.local_view(b_ring, slot), b)


@triton.jit
def gemm(A, B, C, m, n, k, TILE: tl.constexpr, DEPTH: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    rows = row % m
    cols = col % n
    a_ring = tlx.local_alloc((TILE, 32), A.dtype.element_ty, DEPTH)
    b_ring = tlx.local_alloc((32, TILE), B.dtype.element_ty, DEPTH)
    acc = tl.zeros((TILE, TILE), tl.float32)
    for step in tl.static_range(DEPTH - 1):
        _stage(A, B, a_ring, b_ring, step, rows, cols, k, step)
    for i in range(k // 32):
        if i + DEPTH - 1 < k // 32:
            nxt = i + DEPTH - 1
            _stage(A, B, a_ring, b_ring, nxt % DEPTH, rows, cols, k, nxt)
        tl.debug_barrier()
        a = tlx.local_load(tlx.local_view(a_ring, i % DEPTH))
        b = tlx.local_load(tlx.local_view(b_ring, i % DEPTH))
        tl.debug_barrier()
        acc = tl.dot(a, b, acc)
    tl.store(C + row[:, None] * n + col[None, :], acc,
             mask=(row[:, None] < m) & (col[None, :] < n))
