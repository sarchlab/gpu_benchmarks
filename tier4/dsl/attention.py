"""Online softmax and recomputing self-attention gradients for [B,H,S,D]."""
import triton
import triton.language as tl


@triton.jit
def _scores(q, k, rows, cols, D: tl.constexpr, CAUSAL: tl.constexpr):
    scores = tl.dot(q, tl.trans(k)) * (D ** -0.5)
    if CAUSAL:
        scores = tl.where(rows[:, None] >= cols[None, :], scores, -float("inf"))
    return scores


@triton.jit
def _forward(q, K, V, rows, n, D: tl.constexpr, CAUSAL: tl.constexpr):
    mx = tl.full((64,), -float("inf"), tl.float32)
    den = tl.zeros((64,), tl.float32)
    acc = tl.zeros((64, D), tl.float32)
    stop = (tl.program_id(0) + 1) * 64 if CAUSAL else n
    for j in range(0, stop, 64):
        cols = j + tl.arange(0, 64)
        addr = cols[:, None] * D + tl.arange(0, D)[None, :]
        scores = _scores(q, tl.load(K + addr), rows, cols, D, CAUSAL)
        new_mx = tl.maximum(mx, tl.max(scores, axis=1))
        rescale = tl.exp(mx - new_mx)
        p = tl.exp(scores - new_mx[:, None])
        den = den * rescale + tl.sum(p, axis=1)
        acc = tl.dot(p.to(q.dtype), tl.load(V + addr), acc * rescale[:, None])
        mx = new_mx
    return acc / den[:, None], tl.log(den) + mx


@triton.jit
def attention_forward(Q, K, V, O, n, D: tl.constexpr, CAUSAL: tl.constexpr):
    base = tl.program_id(1) * n * D
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    addr = base + rows[:, None] * D + tl.arange(0, D)[None, :]
    out, lse = _forward(tl.load(Q + addr), K + base, V + base, rows, n, D, CAUSAL)
    tl.store(O + addr, out)


@triton.jit
def attention_dq(Q, K, V, DO, LSE, Delta, DQ, n, D: tl.constexpr, CAUSAL: tl.constexpr):
    h = tl.program_id(1) * n
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    addr = (h + rows[:, None]) * D + tl.arange(0, D)[None, :]
    q = tl.load(Q + addr)
    do = tl.load(DO + addr)
    out, lse = _forward(q, K + h * D, V + h * D, rows, n, D, CAUSAL)
    delta = tl.sum(do.to(tl.float32) * out, axis=1)
    tl.store(LSE + h + rows, lse)
    tl.store(Delta + h + rows, delta)
    dq = tl.zeros((64, D), tl.float32)
    stop = (tl.program_id(0) + 1) * 64 if CAUSAL else n
    for j in range(0, stop, 64):
        cols = j + tl.arange(0, 64)
        kv = (h + cols[:, None]) * D + tl.arange(0, D)[None, :]
        k = tl.load(K + kv)
        prob = tl.exp(_scores(q, k, rows, cols, D, CAUSAL) - lse[:, None])
        dp = tl.dot(do, tl.trans(tl.load(V + kv)))
        ds = prob * (dp - delta[:, None])
        dq = tl.dot(ds.to(q.dtype), k, dq)
    tl.store(DQ + addr, dq * (D ** -0.5))


@triton.jit
def attention_dkv(Q, K, V, DO, LSE, Delta, DK, DV, n, D: tl.constexpr, CAUSAL: tl.constexpr):
    h = tl.program_id(1) * n
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    addr = (h + cols[:, None]) * D + tl.arange(0, D)[None, :]
    k = tl.load(K + addr)
    v = tl.load(V + addr)
    dk = tl.zeros((64, D), tl.float32)
    dv = tl.zeros((64, D), tl.float32)
    start = tl.program_id(0) * 64 if CAUSAL else 0
    for i in range(start, n, 64):
        rows = i + tl.arange(0, 64)
        qaddr = (h + rows[:, None]) * D + tl.arange(0, D)[None, :]
        q = tl.load(Q + qaddr)
        do = tl.load(DO + qaddr)
        lse = tl.load(LSE + h + rows)
        delta = tl.load(Delta + h + rows)
        prob = tl.exp(_scores(q, k, rows, cols, D, CAUSAL) - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = prob * (dp - delta[:, None])
        dk = tl.dot(tl.trans(ds.to(q.dtype)), q, dk)
        dv = tl.dot(tl.trans(prob.to(q.dtype)), do, dv)
    tl.store(DK + addr, dk * (D ** -0.5))
    tl.store(DV + addr, dv)
