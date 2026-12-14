"""Native FlyDSL wave collectives and CDNA3 tiled matrix operations."""
import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, gpu
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, Vector, full

TYPES = {"fp16": fx.Float16, "fp32": fx.Float32, "bf16": fx.BFloat16,
         "fp8": fx.Uint64}  # one packed 8-element FNUZ operand per lane


def pointwise(block, threads):
    @flyc.kernel
    def vector_add(x: fx.Pointer, y: fx.Pointer, out: fx.Pointer):
        start = fx.block_idx.x * block + fx.thread_idx.x
        for j in fx.range_constexpr(0, block, threads):
            out[start + j] = x[start + j] + y[start + j]

    return vector_add


def reduce_kernel(block, threads, is_sum):
    reducer = fx.coop.BlockReduce[fx.Float32, threads]
    storage = reducer.SharedStorage

    @flyc.kernel
    def reduction(x: fx.Pointer, out: fx.Pointer, n: fx.Int32):
        scratch = fx.SharedAllocator().allocate(storage).peek()
        start = fx.block_idx.x * block + fx.thread_idx.x
        if fx.const_expr(is_sum):
            acc = fx.Float32(0.)
        else:
            acc = fx.Float32(-float("inf"))
        for j in fx.range_constexpr(0, block, threads):
            if start + j < n:
                value = x[start + j].to(fx.Float32)
                if fx.const_expr(is_sum):
                    acc = acc + value
                else:
                    acc = arith.max(acc, value)
        if fx.const_expr(is_sum):
            result = reducer(acc, ReductionOp.ADD, storage=scratch)
        else:
            result = reducer(acc, ReductionOp.MAX, storage=scratch)
        if fx.thread_idx.x == 0:
            out[fx.block_idx.x] = result

    return reduction


def row_kernel(cols, threads, rms, dtype):
    reducer = fx.coop.BlockReduce[fx.Float32, threads]
    storage = reducer.SharedStorage

    @flyc.kernel
    def row(x: fx.Pointer, weight: fx.Pointer, out: fx.Pointer):
        scratch = fx.SharedAllocator().allocate(storage).peek()
        start = fx.block_idx.x * cols
        tid = fx.thread_idx.x
        if fx.const_expr(rms):
            ss = fx.Float32(0.)
            for j in fx.range_constexpr(0, cols, threads):
                val = x[start + tid + j].to(fx.Float32)
                ss = ss + val * val
            total = reducer(ss, ReductionOp.ADD, storage=scratch)
            scale = fmath.rsqrt(total / cols + 1.0e-5)
            for j in fx.range_constexpr(0, cols, threads):
                val = x[start + tid + j].to(fx.Float32)
                result = val * scale * weight[tid + j].to(fx.Float32)
                out[start + tid + j] = result.to(dtype)
        else:
            mx = fx.Float32(-float("inf"))
            for j in fx.range_constexpr(0, cols, threads):
                if tid + j < cols:
                    mx = arith.max(mx, x[start + tid + j].to(fx.Float32))
            maximum = reducer(mx, ReductionOp.MAX, storage=scratch)
            gpu.barrier()
            ss = fx.Float32(0.)
            for j in fx.range_constexpr(0, cols, threads):
                if tid + j < cols:
                    val = x[start + tid + j].to(fx.Float32)
                    ss = ss + fmath.exp2((val - maximum) * 1.4426950408889634)
            total = reducer(ss, ReductionOp.ADD, storage=scratch)
            for j in fx.range_constexpr(0, cols, threads):
                if tid + j < cols:
                    val = x[start + tid + j].to(fx.Float32)
                    result = fmath.exp2((val - maximum) * 1.4426950408889634) / total
                    out[start + tid + j] = result.to(dtype)

    return row


def matrix(dtype, output):
    """A 2x2 wave tile. Each wave accumulates a single 16x16 fragment."""
    packed = dtype == "fp8"
    depth = 32 if packed else 16
    mma = {"fp16": fx.rocdl.mfma_f32_16x16x16f16,
           "bf16": fx.rocdl.mfma_f32_16x16x16bf16_1k,
           "fp8": fx.rocdl.mfma_f32_16x16x32_fp8_fp8}[dtype]

    @flyc.kernel
    def gemm(a: fx.Pointer, b: fx.Pointer, out: fx.Pointer, m: fx.Int32, n: fx.Int32, k: fx.Int32):
        lane = fx.thread_idx.x % 64
        wave = fx.thread_idx.x // 64
        i = fx.block_idx.x * 32 + (wave // 2) * 16
        j = fx.block_idx.y * 32 + (wave % 2) * 16
        ai = (i + lane % 16) % m
        bj = (j + lane % 16) % n
        group = lane // 16
        acc = full((4,), 0., fx.Float32)
        for t in range(k // depth):
            if fx.const_expr(packed):
                x = a[ai * (k // 8) + t * 4 + group]
                y = b[bj * (k // 8) + t * 4 + group]
            else:
                off = (t * 4 + group) * 4
                x = Vector.from_elements([a[ai * k + off + q] for q in range(4)])
                y = Vector.from_elements([b[bj * k + off + q] for q in range(4)])
            if fx.const_expr(dtype == "bf16"):
                x = x.bitcast(fx.Int16)
                y = y.bitcast(fx.Int16)
            acc = Vector(mma(acc.type, [x, y, acc]), (4,), fx.Float32)
        col = j + lane % 16
        for r in fx.range_constexpr(4):
            row = i + group * 4 + r
            if row < m:
                if col < n:
                    out[row * n + col] = acc[r].to(output)

    return gemm


def fly_binary(op, types, warps, const):
    threads = warps * 64
    if op == "vector_add":
        fn = pointwise(const["BLOCK"], threads)
    elif op == "reduction":
        fn = reduce_kernel(const["BLOCK"], threads, const["IS_SUM"])
    elif op in ("rmsnorm", "softmax"):
        if op == "rmsnorm" and const["N"] % threads:
            raise ValueError("RMSNorm requires whole workgroups")
        fn = row_kernel(const["N"], threads, op == "rmsnorm", TYPES[types[0]])
    else:
        fn = matrix(types[0], TYPES[types[2]])

    if len(types) == 6:
        @flyc.jit
        def launch(a: fx.Pointer, b: fx.Pointer, c: fx.Pointer, m: fx.Int32,
                   n: fx.Int32, k: fx.Int32):
            fn(a, b, c, m, n, k).launch(grid=((m+31)//32, (n+31)//32, 1), block=(threads, 1, 1))
    elif op == "reduction":
        block = const["BLOCK"]

        @flyc.jit
        def launch(a: fx.Pointer, b: fx.Pointer, n: fx.Int32):
            fn(a, b, n).launch(grid=((n+block-1)//block, 1, 1), block=(threads, 1, 1))
    else:
        @flyc.jit
        def launch(a: fx.Pointer, b: fx.Pointer, c: fx.Pointer, groups: fx.Int32):
            fn(a, b, c).launch(grid=(groups, 1, 1), block=(threads, 1, 1))

    args = [1 if dt == "int" else flyc.from_c_void_p(TYPES[dt], None) for dt in types]
    if types[-1] != "int":
        args.append(1)
    compiled = flyc.compile(launch, *args, compile_only=True)
    image, = compiled.binaries().values()
    return bytes(image), 0, flydsl.__version__
