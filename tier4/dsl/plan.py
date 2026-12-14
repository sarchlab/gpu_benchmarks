"""Shared launch problem descriptions, independent of device and compiler state."""
import base64
from dataclasses import dataclass, field
import struct

from cases import dimensions


def divup(n, block):
    return (n + block - 1) // block


@dataclass
class Launch:
    name: str
    grid: tuple                 # in workgroups
    args: tuple                 # ordered buffer names or int32s
    warps: int = 4
    stages: int = 1
    constants: dict = field(default_factory=dict)


@dataclass
class Plan:
    buffers: dict = field(default_factory=dict)
    launches: list = field(default_factory=list)

    def add(self, name, dtype, n, role="input", seed=0):
        self.buffers[name] = dict(name=name, dtype=dtype, elements=n, seed=seed, role=role)

    def table(self, name, values):
        self.add(name, "i32", len(values))
        data = struct.pack(f"<{len(values)}i", *values)
        self.buffers[name]["data"] = base64.b64encode(data).decode()

    def launch(self, name, grid, args, warps=4, stages=1, **constants):
        self.launches.append(Launch(name, grid, args, warps, stages, constants))


def make_plan(case):
    n, op, opts = case["size"], case["op"], case["params"]
    dt, block = opts["dtype"], opts.get("block")
    p = Plan()
    if op in ("vector_add", "dropout"):
        p.add("x", dt, n, seed=1)
        p.add("out", dt, n, "output")
        grid = (n // block, 1, 1)
        if op == "vector_add":
            p.add("y", dt, n, seed=2)
            p.launch(op, grid, ("x", "y", "out"), opts["warps"], BLOCK=block)
        else:
            p.launch(op, grid, ("x", "out"), BLOCK=block, PCT=opts["drop_pct"])
    elif op == "reduction":
        p.add("x", dt, n, seed=1)
        src = "x"
        while n > 1:
            groups = divup(n, block)
            dst = "out" if groups == 1 else f"tmp{len(p.launches)}"
            p.add(dst, "fp32", groups, "output" if groups == 1 else "workspace")
            p.launch(op, (groups, 1, 1), (src, dst, n), BLOCK=block, IS_SUM=opts["reduce"] == "sum")
            src, n = dst, groups
    elif op in ("rmsnorm", "softmax"):
        rows, cols = (n, opts["hidden"]) if op == "rmsnorm" else (opts["rows"], n)
        p.add("x", dt, rows * cols, seed=1)
        p.add("out", dt, rows * cols, "output")
        if op == "rmsnorm":
            p.add("weight", dt, cols, seed=2)
            p.launch(op, (rows, 1, 1), ("x", "weight", "out"), N=cols)
        else:
            p.launch(op, (rows, 1, 1), (("x", "x", "out") if case["dsl"] == "flydsl" else ("x", "out")), N=cols)
    elif op in ("gemm", "fp8_gemm", "pipeline_gemm", "split_k"):
        m, cols, k = dimensions(case)
        p.add("a", dt, m * k, seed=1)
        p.add("b", dt, cols * k, seed=2)
        split = op == "split_k"
        out = "fp32" if split else ("fp16" if dt == "fp8" else dt)
        p.add("out", out, m * cols, "output")
        tile = opts.get("tile", 32 if case["dsl"] == "flydsl" else 64)
        partitions = opts.get("splits", 1)
        grid = (divup(m, tile), divup(cols, tile), partitions)
        # For all DSLs B is stored as [N,K] (logical NT). Every K tile is full.
        p.launch(op, grid, ("a", "b", "out", m, cols, k), stages=opts.get("stages", 2),
                 TILE=tile, SPLITS=partitions)
    elif op == "moe":
        moe(p, n, opts)
    elif op == "paged_decode":
        decode(p, n, opts)
    elif op in ("attention_forward", "attention_backward"):
        attention(p, n, opts, op)
    else:
        raise ValueError(op)
    return p


def moe(p, n, opts):
    e, top = opts["experts"], opts["top_k"]
    routes = [[] for _ in range(e)]
    for token in range(n):
        # In the skewed case the same top experts get 3/4 of token routes.
        base = token if opts["routing"] == "balanced" or token % 4 == 0 else 0
        for choice in range(top):
            routes[(base + choice) % e].append(token)
    p.add("x", "bf16", n * 1024, seed=1)
    p.add("weight", "bf16", e * 1024 * 1024, seed=2)
    p.add("out", "bf16", n * top * 1024, "output")
    tokens, tiles = [], []
    for expert, ids in enumerate(routes):
        start = len(tokens)
        tokens.extend(ids)
        for row in range(start, len(tokens), 32):
            tiles.extend([expert, row, len(tokens)])
    p.table("tokens", tokens)
    p.table("tiles", tiles)
    work = len(tiles) // 3 * 32
    groups = min(work, 304) if opts["persistent"] == "on" else work
    p.launch("moe", (groups, 1, 1), ("x", "weight", "out", "tokens", "tiles", work),
             PERSISTENT=opts["persistent"] == "on")


def decode(p, n, opts):
    batch, heads, page = opts["batch"], opts["kv_heads"], opts["page"]
    pages = n // page
    # A bounded pool is shared. Different base pages avoid identical requests,
    # including short contexts with fewer logical pages than batch entries.
    pool = max(batch, pages)
    p.table("pages", [(b + 5 * j) % pool for b in range(batch) for j in range(pages)])
    p.add("q", "bf16", batch * 32 * 128, seed=1)
    p.add("k", "bf16", pool * page * heads * 128, seed=2)
    p.add("v", "bf16", pool * page * heads * 128, seed=3)
    p.add("out", "bf16", batch * 32 * 128, "output")
    p.launch("paged_decode", (32, batch, 1), ("q", "k", "v", "out", "pages", n), PAGE=page, HK=heads)


def attention(p, n, opts, op):
    dt, d, bh = opts["dtype"], opts["head_dim"], opts["batch"] * 8
    for seed, name in enumerate(("q", "k", "v"), 1):
        p.add(name, dt, bh * n * d, seed=seed)
    constants = dict(D=d, CAUSAL=opts["causal"] == "on")
    grid = (n // 64, bh, 1)
    if op == "attention_forward":
        p.add("out", dt, bh * n * d, "output")
        p.launch(op, grid, ("q", "k", "v", "out", n), **constants)
    else:
        p.add("do", dt, bh * n * d, seed=4)
        for dest in ("dq", "dk", "dv"):
            p.add(dest, dt, bh * n * d, "output")
        for dst in ("lse", "delta"):
            p.add(dst, "fp32", bh * n, "workspace")
        args = ("q", "k", "v", "do", "lse", "delta")
        p.launch("attention_dq", grid, args + ("dq", n), **constants)
        p.launch("attention_dkv", grid, args + ("dk", "dv", n), **constants)
