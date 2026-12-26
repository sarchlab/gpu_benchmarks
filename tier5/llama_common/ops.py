"""Wave64 Triton operators compiled offline. All rows are contiguous."""
import triton
import triton.language as tl


@triton.jit
def embed(Ids, W, X, D: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, triton.next_power_of_2(D))
    tok = tl.load(Ids + row)
    tl.store(X + row*D + i, tl.load(W + tok*D + i, i < D, 0.), i < D)


@triton.jit
def quantize(X, Y, Scale, K: tl.constexpr, FP8_MAX: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, triton.next_power_of_2(K))
    x = tl.load(X + row*K + i, i < K, 0.).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-12) / FP8_MAX
    tl.store(Scale + row, scale)
    tl.store(Y + row*K + i, x/scale, i < K)


@triton.jit
def projection(X, W, Out, XScale, WScale, m, n, k, FP8: tl.constexpr):
    # Uneven inner dimensions (Stories260K) and row/column scaled FP8.
    r = tl.program_id(0)*32 + tl.arange(0, 32)
    c = tl.program_id(1)*64 + tl.arange(0, 64)
    acc = tl.zeros((32, 64), tl.float32)
    for start in range(0, k, 32):
        j = start + tl.arange(0, 32)
        a = tl.load(X + r[:, None]*k + j[None, :], (r[:, None] < m) & (j[None, :] < k), 0.)
        b = tl.load(W + c[None, :]*k + j[:, None], (c[None, :] < n) & (j[:, None] < k), 0.)
        acc = tl.dot(a, b, acc)
    if FP8:
        acc *= tl.load(XScale+r, r < m, 0.)[:, None] * tl.load(WScale+c, c < n, 0.)[None, :]
    tl.store(Out + r[:, None]*n + c[None, :], acc, (r[:, None] < m) & (c[None, :] < n))


@triton.jit
def rope_kv(QKV, Q, K, V, seq, offset, capacity, H: tl.constexpr, G: tl.constexpr,
            D: tl.constexpr, THETA: tl.constexpr):
    # One row owns H query and G key heads. The KV head and value are
    # written only once even when multiple queries share the same KV.
    row = tl.program_id(0)
    pos = row % seq + offset
    col = tl.arange(0, triton.next_power_of_2((H+G)*D))
    valid = col < (H+G)*D
    base = row * ((H+2*G)*D)
    pair = (col % D) // 2
    angle = pos * tl.exp((-2.0 * tl.log(THETA * 1.) / D) * pair)
    x = tl.load(QKV + base + col, valid, 0.).to(tl.float32)
    y = tl.load(QKV + base + (col ^ 1), valid, 0.).to(tl.float32)
    z = x * tl.cos(angle) + tl.where(col % 2 == 0, -y, y) * tl.sin(angle)
    tl.store(Q + row*H*D + col, z, col < H*D)
    dest = (row//seq * capacity + pos)*G*D
    tl.store(K + dest + col - H*D, z, valid & (col >= H*D))
    v = tl.load(QKV + base + (H+G)*D + col, col < G*D, 0.)
    tl.store(V + dest + col, v, col < G*D)


@triton.jit
def attention(Q, K, V, Out, seq, offset, capacity, H: tl.constexpr, G: tl.constexpr,
              D: tl.constexpr, PAD: tl.constexpr, TILE: tl.constexpr):
    # Online causal softmax. For decode there is one real query per block.
    b, h = tl.program_id(2), tl.program_id(1)
    kv_head = h // (H // G)
    i = tl.program_id(0)*TILE + tl.arange(0, TILE)
    c = tl.arange(0, PAD)
    q_idx = ((b*seq + i[:, None])*H + h)*D + c[None, :]
    valid = (i[:, None] < seq) & (c[None, :] < D)
    q = tl.load(Q + q_idx, valid, 0.)
    mx = tl.full((TILE,), -float("inf"), tl.float32)
    den = tl.zeros((TILE,), tl.float32)
    acc = tl.zeros((TILE, PAD), tl.float32)
    stop = offset + tl.minimum((tl.program_id(0)+1)*TILE, seq)
    for j in range(0, stop, 32):
        p = j + tl.arange(0, 32)
        idx = ((b*capacity + p[:, None])*G + kv_head)*D + c[None, :]
        mask = (p[:, None] < stop) & (c[None, :] < D)
        k = tl.load(K + idx, mask, 0.)
        v = tl.load(V + idx, mask, 0.)
        s = tl.dot(q, tl.trans(k)) * (D ** -0.5)
        s = tl.where((p[None, :] <= offset + i[:, None]) & (p[None, :] < stop),
                     s, -float("inf"))
        new_max = tl.maximum(mx, tl.max(s, axis=1))
        prob = tl.exp(s - new_max[:, None])
        factor = tl.exp(mx - new_max)
        den = den * factor + tl.sum(prob, axis=1)
        acc = tl.dot(prob.to(q.dtype), v, acc * factor[:, None])
        mx = new_max
    tl.store(Out + q_idx, acc / den[:, None], valid)


@triton.jit
def residual(X, Delta, count):
    i = tl.program_id(0)*1024 + tl.arange(0, 1024)
    x = tl.load(X+i, i < count, 0.).to(tl.float32)
    d = tl.load(Delta+i, i < count, 0.).to(tl.float32)
    tl.store(X+i, x+d, i < count)


@triton.jit
def silu_mul(GateUp, Out, W: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, triton.next_power_of_2(W))
    gate = tl.load(GateUp + r*2*W + i, i < W, 0.).to(tl.float32)
    up = tl.load(GateUp + r*2*W + W + i, i < W, 0.).to(tl.float32)
    tl.store(Out + r*W + i, gate * tl.sigmoid(gate) * up, i < W)


@triton.jit
def last(X, Y, seq, D: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, triton.next_power_of_2(D))
    x = tl.load(X + ((b+1)*seq-1)*D + i, i < D, 0.)
    tl.store(Y + b*D + i, x, i < D)


@triton.jit
def greedy(Logits, Tokens, vocab):
    b = tl.program_id(0)
    c = tl.arange(0, 1024)
    best = tl.full((1024,), -float("inf"), tl.float32)
    index = c
    for start in range(0, vocab, 1024):
        x = tl.load(Logits + b*vocab + start + c, start+c < vocab,
                    -float("inf")).to(tl.float32)
        index = tl.where(x > best, start+c, index)
        best = tl.maximum(best, x)
    peak = tl.max(best, axis=0)
    tl.store(Tokens+b, tl.min(tl.where(best == peak, index, vocab), axis=0))
