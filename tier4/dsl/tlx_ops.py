"""A gfx942 TLX GEMM. Explicit global to VGPR to LDS ring, one consumer per slot."""
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit
def _pair(A, B, rows, cols, k, step):
    idx = step * 32 + tl.arange(0, 32)
    a = tl.load(A + rows[:, None] * k + idx[None, :])
    b = tl.load(B + cols[None, :] * k + idx[:, None])
    return a, b


@triton.jit
def _place(a_ring, b_ring, slot, a, b):
    tlx.local_store(tlx.local_view(a_ring, slot), a)
    tlx.local_store(tlx.local_view(b_ring, slot), b)


@triton.jit
def _consume(a_ring, b_ring, slot, acc):
    a = tlx.local_load(tlx.local_view(a_ring, slot))
    b = tlx.local_load(tlx.local_view(b_ring, slot))
    return tl.dot(a, b, acc)


@triton.jit
def gemm(A, B, C, m, n, k, TILE: tl.constexpr, DEPTH: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    rows = row % m
    cols = col % n
    a_ring = tlx.local_alloc((TILE, 32), A.dtype.element_ty, DEPTH)
    b_ring = tlx.local_alloc((32, TILE), B.dtype.element_ty, DEPTH)
    acc = tl.zeros((TILE, TILE), tl.float32)
    if DEPTH == 1:
        for i in range(k // 32):
            a, b = _pair(A, B, rows, cols, k, i)
            _place(a_ring, b_ring, 0, a, b)
            tl.debug_barrier()
            acc = _consume(a_ring, b_ring, 0, acc)
            tl.debug_barrier()
    else:
        for step in tl.static_range(DEPTH - 1):
            a, b = _pair(A, B, rows, cols, k, step)
            _place(a_ring, b_ring, step, a, b)
        tl.debug_barrier()
        steps = k // 32 - (DEPTH - 1)
        for i in range(steps):
            # Overlap future global loads with the current tile's dot.
            # The write slot is distinct from the current read slot.
            nxt = i + DEPTH - 1
            a, b = _pair(A, B, rows, cols, k, nxt)
            acc = _consume(a_ring, b_ring, i % DEPTH, acc)
            _place(a_ring, b_ring, nxt % DEPTH, a, b)
            tl.debug_barrier()
        for tail in tl.static_range(DEPTH - 1):
            acc = _consume(a_ring, b_ring, (steps + tail) % DEPTH, acc)
    tl.store(C + row[:, None] * n + col[None, :], acc,
             mask=(row[:, None] < m) & (col[None, :] < n))
