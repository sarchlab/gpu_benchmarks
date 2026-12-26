"""The ordered forward pass, shared by offline compilation and native execution."""
from dataclasses import dataclass

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import MODELS


@dataclass(frozen=True)
class Ptr:
    name: str
    dtype: str
    offset: int = 0


@dataclass
class Call:
    op: str
    fn: str
    step: int
    layer: int
    grid: tuple
    block: tuple
    args: tuple
    constants: dict

    def signature(self):
        if self.fn == "lt":
            return " ".join(map(str, [self.args[0].dtype, *self.args[3:]]))
        types = [a.dtype if isinstance(a, Ptr) else "int" for a in self.args]
        return " ".join([self.fn, *types, *map(str, self.constants.values())])


def divup(n, k):
    return (n+k-1)//k


def buffers(case):
    m = MODELS[case["model_size"]]
    b, c, g = case["batch"], case["context"], case["generated"]
    d, h, kv = m.dim, m.hidden, m.kv_dim
    rows = b*c
    # Byte sizes. The same scratch is overwritten by each block and step.
    # Reserve one last K tile for masked overreads by the library.
    sizes = dict(kv=4*m.layers*b*(c+g-1)*kv, x=2*rows*d,
                 norm=2*rows*d+4096, qkv=2*rows*(d+2*kv), q=2*rows*d,
                 attn=2*rows*d+4096, delta=2*rows*d, gate=4*rows*h,
                 hidden=2*rows*h+4096, last=2*b*d, tokens=4*g*b, logits=2*g*b*m.vocab)
    if case["precision"] == "fp8":
        sizes.update(quant=rows*max(h, d), scales=4*rows)
    return [dict(name=name, bytes=n, zero=name in ("tokens", "logits"))
            for name, n in sizes.items()]


def calls(case, offsets=None):
    m = MODELS[case["model_size"]]
    b, c, g = case["batch"], case["context"], case["generated"]
    d, h, kv = m.dim, m.hidden, m.kv_dim
    fp8 = case["precision"] == "fp8"
    dt = "bf16" if fp8 else case["precision"]
    capacity = c+g-1
    cache_bytes = 2*b*capacity*kv

    def p(name, offset=0):
        return Ptr(name, dt, offset)

    def weight(name, dtype=dt):
        return Ptr("weights", dtype, offsets[name] if offsets is not None else 0)

    def triton(op, fn, grid, args, **const):
        if isinstance(grid, int):
            grid = (grid, 1, 1)
        return Call(op, fn, step, layer, grid, (256, 1, 1), args, const)

    def norm(src, count, op):
        # aiter::pick_dims specializes all six widths to one wave per row.
        packed = min(count, 16 if count < 256 else 4)
        return Call(op, "rmsnorm", step, layer, (divup(count, packed), 1, 1),
                    (64, packed, 1), (p("norm"), src, weight(prefix+op),
                    None, None, 1e-5, count, d, d, 0), {})

    def linear(src, dest, name, rows, cols, width):
        w = weight(prefix+name, amd.fp8_type() if fp8 else dt)
        # Keep Stories260K's irregular FFN (width 172) and its other
        # projections on the same masked Triton kernel.
        if not fp8 and m.hidden % 16 == 0:
            yield Call(name, "lt", step, layer, (), (), (src, w, dest, rows, cols, width), {})
            return
        xs = ws = None
        if fp8:
            xs = Ptr("scales", "fp32")
            ws = weight(prefix+name+".scale", "fp32")
            quant = Ptr("quant", amd.fp8_type())
            yield triton("quantize_"+name, "quantize", rows, (src, quant, xs), K=width, FP8_MAX=amd.fp8_max())
            src = quant
        yield triton(name, "projection", (divup(rows, 32), divup(cols, 64), 1),
                     (src, w, dest, xs, ws, rows, cols, width), FP8=fp8)

    def residual():
        return triton("residual", "residual", divup(rows*d, 1024), (p("x"), p("delta"), rows*d))

    for step in range(g):
        layer = -1
        seq, pos = (c, 0) if step == 0 else (1, c+step-1)
        rows = b*seq
        source = Ptr("prompt", "i32") if step == 0 else Ptr("tokens", "i32", 4*b*(step-1))
        yield triton("embed", "embed", rows, (source, weight("embed"), p("x")), D=d)
        for layer in range(m.layers):
            prefix = str(layer) + "."
            yield norm(p("x"), rows, "attn_norm")
            yield from linear(p("norm"), p("qkv"), "qkv", rows, d+2*kv, d)
            k = p("kv", 2*layer*cache_bytes)
            v = p("kv", (2*layer+1)*cache_bytes)
            yield triton("rope_kv", "rope_kv", rows,
                         (p("qkv"), p("q"), k, v, seq, pos, capacity),
                         H=m.heads, G=m.kv_heads, D=m.head_dim, THETA=m.theta)
            tile = 16 if seq == 1 else 32
            yield triton("attention", "attention", (divup(seq, tile), m.heads, b),
                         (p("q"), k, v, p("attn"), seq, pos, capacity),
                         H=m.heads, G=m.kv_heads, D=m.head_dim, PAD=16 if m.head_dim == 8 else 64,
                         TILE=tile)
            yield from linear(p("attn"), p("delta"), "o", rows, d, d)
            yield residual()
            yield norm(p("x"), rows, "ffn_norm")
            yield from linear(p("norm"), p("gate"), "gate_up", rows, 2*h, d)
            yield triton("silu_mul", "silu_mul", rows, (p("gate"), p("hidden")), W=h)
            yield from linear(p("hidden"), p("delta"), "down", rows, d, h)
            yield residual()
        layer, prefix = -1, ""
        if seq > 1:
            yield triton("last", "last", b, (p("x"), p("last"), seq), D=d)
        yield norm(p("last" if seq > 1 else "x"), b, "norm")
        logits = p("logits", 2*step*b*m.vocab)
        yield from linear(p("norm"), logits, "head", b, m.vocab, d)
        yield triton("argmax", "greedy", b, (logits, Ptr("tokens", "i32", 4*b*step), m.vocab))
