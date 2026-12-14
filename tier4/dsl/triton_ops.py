"""Triton kernels for CDNA3. Launch dimensions are defined in plan.py."""
import triton
import triton.language as tl


@triton.jit
def vector_add(X, Y, Out, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Out + i, tl.load(X + i) + tl.load(Y + i))


@triton.jit
def reduction(X, Out, n, BLOCK: tl.constexpr, IS_SUM: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if IS_SUM:
        x = tl.load(X + i, i < n, other=0.).to(tl.float32)
        val = tl.sum(x, axis=0)
    else:
        x = tl.load(X + i, i < n, other=-float("inf")).to(tl.float32)
        val = tl.max(x, axis=0)
    tl.store(Out + tl.program_id(0), val)


@triton.jit
def dropout(X, Out, BLOCK: tl.constexpr, PCT: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Use the same counter hash as the input generator, with a distinct seed.
    # This also gives a reproducible independent oracle for the exact mask.
    r = (i + 57319).to(tl.uint32)
    r = ((r ^ (r >> 16)) * 0x7feb352d).to(tl.uint32)
    r = ((r ^ (r >> 15)) * 0x846ca68b).to(tl.uint32)
    r = r ^ (r >> 16)
    x = tl.load(X + i).to(tl.float32)
    tl.store(Out + i, tl.where((r % 100) >= PCT, x * (100.0 / (100 - PCT)), 0.0))


@triton.jit
def rmsnorm(X, Weight, Out, N: tl.constexpr):
    cols = tl.arange(0, N)
    i = tl.program_id(0) * N + cols
    x = tl.load(X + i).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + 1.0e-5)
    tl.store(Out + i, x * inv * tl.load(Weight + cols).to(tl.float32))


@triton.jit
def softmax(X, Out, N: tl.constexpr):
    cols = tl.arange(0, triton.next_power_of_2(N))
    i = tl.program_id(0) * N + cols
    x = tl.load(X + i, mask=cols < N, other=-float("inf")).to(tl.float32)
    x = tl.exp(x - tl.max(x, axis=0))
    tl.store(Out + i, x / tl.sum(x, axis=0), mask=cols < N)


@triton.jit
def _pair(A, B, rows, cols, k, off):
    kk = off + tl.arange(0, 32)
    a = tl.load(A + rows[:, None] * k + kk[None, :])
    b = tl.load(B + cols[None, :] * k + kk[:, None])
    return a, b


@triton.jit
def pipeline_gemm(A, B, C, m, n, k, TILE: tl.constexpr, DEPTH: tl.constexpr):
    # Compiler num_stages alone can collapse to identical machine code on CDNA3.
    # Stage the next 0, 1 or 2 operand pairs explicitly, then drain in K order.
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    j = tl.program_id(1) * TILE + tl.arange(0, TILE)
    rows, cols = i % m, j % n
    acc = tl.zeros((TILE, TILE), tl.float32)
    if DEPTH >= 2:
        a0, b0 = _pair(A, B, rows, cols, k, 0)
    if DEPTH == 3:
        a1, b1 = _pair(A, B, rows, cols, k, 32)
    for t in range(32 * (DEPTH - 1), k, 32):
        a, b = _pair(A, B, rows, cols, k, t)
        if DEPTH == 1:
            acc = tl.dot(a, b, acc)
        else:
            acc = tl.dot(a0, b0, acc)
            if DEPTH == 2:
                a0, b0 = a, b
            else:
                a0, b0 = a1, b1
                a1, b1 = a, b
    if DEPTH >= 2:
        acc = tl.dot(a0, b0, acc)
    if DEPTH == 3:
        acc = tl.dot(a1, b1, acc)
    tl.store(C + i[:, None] * n + j[None, :], acc,
             mask=(i[:, None] < m) & (j[None, :] < n))


@triton.jit
def matmul(A, B, C, m, n, k, TILE: tl.constexpr, SPLITS: tl.constexpr, ATOMIC: tl.constexpr, DEPTH: tl.constexpr):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    start = tl.program_id(2) * (k // SPLITS)
    acc = tl.zeros((TILE, TILE), tl.float32)
    for i in tl.range(0, k // SPLITS, 32, num_stages=DEPTH):
        kk = start + i + tl.arange(0, 32)
        a = tl.load(A + (rows % m)[:, None] * k + kk[None, :])
        b = tl.load(B + (cols % n)[None, :] * k + kk[:, None])
        acc = tl.dot(a, b, acc)
    dest = C + rows[:, None] * n + cols[None, :]
    valid = (rows[:, None] < m) & (cols[None, :] < n)
    if ATOMIC:
        tl.atomic_add(dest, acc, mask=valid, sem="relaxed")
    else:
        tl.store(dest, acc, mask=valid)


@triton.jit
def _expert_tile(X, Weight, Out, Tokens, Tiles, pid):
    t = pid // 32
    expert = tl.load(Tiles + t * 3)
    row = tl.load(Tiles + t * 3 + 1) + tl.arange(0, 32)
    end = tl.load(Tiles + t * 3 + 2)
    ids = tl.load(Tokens + row, mask=row < end, other=0)
    col = (pid % 32) * 32 + tl.arange(0, 32)
    w = Weight + expert * 1024 * 1024
    acc = tl.zeros((32, 32), tl.float32)
    for i in range(0, 1024, 32):
        k = i + tl.arange(0, 32)
        a = tl.load(X + ids[:, None] * 1024 + k[None, :])
        b = tl.load(w + col[None, :] * 1024 + k[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(Out + row[:, None] * 1024 + col[None, :], acc, mask=row[:, None] < end)


@triton.jit
def moe(X, Weight, Out, Tokens, Tiles, work, PERSISTENT: tl.constexpr):
    if PERSISTENT:
        for pid in range(tl.program_id(0), work, tl.num_programs(0)):
            _expert_tile(X, Weight, Out, Tokens, Tiles, pid)
    else:
        _expert_tile(X, Weight, Out, Tokens, Tiles, tl.program_id(0))


@triton.jit
def paged_decode(Q, K, V, Out, Pages, n, PAGE: tl.constexpr, HK: tl.constexpr):
    head = tl.program_id(0)
    batch = tl.program_id(1)
    d = tl.arange(0, 128)
    dest = (batch * 32 + head) * 128 + d
    q = tl.load(Q + dest).to(tl.float32)
    acc = tl.zeros((128,), tl.float32)
    denom = 0.0
    mx = -float("inf")
    for i in range(0, n // PAGE):
        page = tl.load(Pages + batch * (n // PAGE) + i)
        row = (page * PAGE + tl.arange(0, PAGE)) * HK + head // (32 // HK)
        addr = row[:, None] * 128 + d[None, :]
        key = tl.load(K + addr).to(tl.float32)
        scores = tl.sum(key * q[None, :], axis=1) * (128.0 ** -0.5)
        new_mx = tl.maximum(mx, tl.max(scores, axis=0))
        rescale = tl.exp(mx - new_mx)
        prob = tl.exp(scores - new_mx)
        denom = denom * rescale + tl.sum(prob, axis=0)
        value = tl.load(V + addr).to(tl.float32)
        acc = acc * rescale + tl.sum(value * prob[:, None], axis=0)
        mx = new_mx
    tl.store(Out + dest, acc / denom)
