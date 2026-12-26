"""Deterministic host buffers and independent CPU oracles for Tier 4."""
import base64

import ml_dtypes
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import dimensions

DTYPES = {"fp32": np.float32, "fp16": np.float16, "bf16": ml_dtypes.bfloat16,
          "fp8": amd.fp8_dtype(), "i32": np.int32}


def mix(x):
    x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
    x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
    return x ^ (x >> 16)


def host_input(spec):
    dtype = DTYPES[spec["dtype"]]
    length = spec["elements"]
    if "data" in spec:
        array = np.frombuffer(base64.b64decode(spec["data"], validate=True), dtype=dtype)
        if array.size != length:
            raise ValueError("invalid metadata length")
        return array
    # Keep the transient working set bounded for wide contexts.
    result = np.empty(length, dtype)
    for i in range(0, length, 1 << 20):
        chunk = result[i:i + (1 << 20)]
        start = i + spec["seed"]
        x = np.arange(start, start + len(chunk), dtype=np.uint32)
        chunk[:] = ((mix(x) % 17).astype(np.float32) - 8) / 16
    return result


def positions(length, count):
    return np.linspace(0, length-1, min(length, count), dtype=np.int64)


def samples(index, values, atol=0., rtol=0.):
    v = np.asarray(values, dtype=np.float32).ravel()
    idx = np.asarray(index).ravel()
    if not len(v) or len(v) > 64 or len(idx) != len(v) or not np.isfinite(v).all():
        raise ValueError("invalid reference samples")
    return dict(indices=idx.tolist(), values=v.tolist(), atol=float(atol), rtol=float(rtol))


def normalized(x):
    w = np.exp(x - x.max(axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True)


def matrix_samples(case, inputs):
    m, n, k = dimensions(case)
    r, c = positions(m, 8), positions(n, 8)
    a = inputs["a"].reshape(m, k)[r].astype(np.float32)
    b = inputs["b"].reshape(n, k)[c].astype(np.float32)
    dtype = next(s["dtype"] for s in case["buffers"] if s["name"] == "out")
    result = (a @ b.T).astype(DTYPES[dtype])
    return samples(r[:, None] * n + c, result)


def moe_samples(p, inputs):
    tokens = inputs["tokens"]
    rows, cols = positions(len(tokens), 8), positions(1024, 8)
    x = inputs["x"].reshape(-1, 1024)
    w = inputs["weight"].reshape(p["experts"], 1024, 1024)
    experts = np.empty(len(tokens), dtype=np.int32)
    for expert, start, stop in inputs["tiles"].reshape(-1, 3):
        experts[start:min(stop, start + 32)] = expert
    result = [w[experts[r], cols].astype(np.float32) @ x[tokens[r]].astype(np.float32)
              for r in rows]
    return samples(rows[:, None] * 1024 + cols, np.asarray(result).astype(DTYPES["bf16"]))


def decode_samples(n, p, inputs):
    batch, heads, page = p["batch"], p["kv_heads"], p["page"]
    table = inputs["pages"].reshape(batch, n // page)
    q = inputs["q"].reshape(batch, 32, 128)
    indices, values = [], []
    dims = positions(128, 4)
    for b in positions(batch, 4):
        for h in positions(32, 4):
            hk = h // (32 // heads)
            def context(name):
                data = inputs[name].reshape(-1, page, heads, 128)
                return data[table[b], :, hk, :].reshape(n, 128).astype(np.float32)
            prob = normalized(context("k") @ q[b, h].astype(np.float32) / np.sqrt(128.))
            values.extend(prob @ context("v")[:, dims])
            indices.extend((b * 32 + h) * 128 + dims)
    return samples(indices, values, atol=1e-5, rtol=.005)


def bf16_dk(logits, prob, dp, q, rows, dims, scale):
    """Model the two BF16 contraction inputs independently of the GPU's LSE and delta."""
    def narrow(x):
        return x.astype(DTYPES["bf16"]).astype(np.float32)

    # The forward path casts unnormalized probabilities using each 64-key
    # tile's running maximum. Express the later online rescalings in closed
    # form. V·dO = dP lets us compute delta without rebuilding the output.
    tiles = logits.reshape(len(q), -1, 64)
    peak = np.maximum.accumulate(tiles.max(axis=2), axis=1)
    weights = np.exp(tiles - peak[:, :, None])
    rescale = np.exp(peak - peak[:, -1:])
    denominator = (weights.sum(axis=2) * rescale).sum(axis=1)
    numerator = (narrow(weights) * dp.reshape(tiles.shape)).sum(axis=2)
    delta = (numerator * rescale).sum(axis=1) / denominator
    ds = narrow(prob[:, rows] * (dp[:, rows] - delta[:, None]))
    return narrow((ds.T @ q[:, dims]) * scale)


def attention_samples(n, p, inputs):
    # Recompute complete heads in FP32. Do not read the kernel's LSE or delta.
    heads, d = p["batch"] * 8, p["head_dim"]
    names = ("dq", "dk", "dv") if "do" in inputs else ("out",)
    refs = {name: [] for name in names}
    indices = []
    narrowed = []
    rows = positions(n, 8)
    dims = positions(d, 4)
    for h in (0, heads - 1):
        def load(name):
            return inputs[name].reshape(heads, n, d)[h].astype(np.float32)
        q, k, v = map(load, ("q", "k", "v"))
        scale = np.float32(d ** -0.5)
        logits = (q @ k.T) * scale
        if p["causal"] == "on":
            logits[np.arange(n)[None, :] > np.arange(n)[:, None]] = -np.inf
        prob = normalized(logits)
        if "do" not in inputs:
            results = (prob[rows] @ v[:, dims],)
        else:
            grad = load("do")
            dp = grad @ v.T
            if p["dtype"] == "bf16":
                narrowed.extend(bf16_dk(logits, prob, dp, q, rows, dims, scale).ravel())
            ds = prob * (dp - (prob * dp).sum(axis=1, keepdims=True)) * scale
            results = (ds[rows] @ k[:, dims], ds[:, rows].T @ q[:, dims],
                       prob[:, rows].T @ grad[:, dims])
        indices.extend(((h * n + rows[:, None]) * d + dims).ravel())
        for name, result in zip(names, results):
            refs[name].extend(result.ravel())
    # The hardware narrows probabilities and score gradients before MFMA.
    tolerance = .015 if p["dtype"] == "bf16" else .003
    checks = {name: samples(indices, vals, atol=tolerance * np.sqrt(np.mean(np.square(vals))),
                            rtol=tolerance) for name, vals in refs.items()}
    if narrowed:
        # Keep the mathematical FP32 oracle except at cancellation-sensitive
        # coordinates where it cannot predict the specified BF16 computation
        # within the existing error budget. Never consult measured outputs.
        dk = checks["dk"]
        close = np.isclose(narrowed, dk["values"], atol=dk["atol"], rtol=dk["rtol"])
        dk["values"] = np.where(close, dk["values"], narrowed).tolist()
    return checks


def expected(case, inputs):
    n, op, p = case["size"], case["op"], case["params"]
    if op.startswith("attention_"):
        return attention_samples(n, p, inputs)
    if op == "moe":
        return {"out": moe_samples(p, inputs)}
    if op == "paged_decode":
        return {"out": decode_samples(n, p, inputs)}
    if "a" in inputs:
        return {"out": matrix_samples(case, inputs)}
    x = inputs["x"]
    if op == "reduction":
        value = x.sum(dtype=np.float64) if p["reduce"] == "sum" else x.max()
        return {"out": samples([0], [value])}
    if op in ("rmsnorm", "softmax"):
        cols = p.get("hidden", n)
        rows = positions(x.size // cols, 8)
        y = x.reshape(-1, cols)[rows].astype(np.float32)
        if op == "rmsnorm":
            y = y * inputs["weight"].astype(np.float32) / np.sqrt((y*y).mean(axis=1, keepdims=True) + 1e-5)
        else:
            y = normalized(y)
        c = positions(cols, 8)
        return {"out": samples(rows[:, None]*cols+c, y[:, c], atol=1e-7, rtol=.005)}
    i = positions(n, 64)
    if op == "vector_add":
        value = x[i] + inputs["y"][i]
    elif op == "dropout":
        pct = p["drop_pct"]
        keep = mix(i.astype(np.uint32) + 57319) % 100 >= pct
        value = np.where(keep, x[i].astype(np.float32) * (100.0 / (100-pct)), 0.)
        value = value.astype(x.dtype)
    else:
        raise ValueError(op)
    return {"out": samples(i, value)}


def verify(buffer, actual):
    # Always read the whole output and reject any nonfinite value.
    ref = buffer["expected"]
    if not np.isfinite(actual).all():
        raise ValueError(f"nonfinite {buffer['name']}")
    got = actual[ref["indices"]].astype(np.float32)
    np.testing.assert_allclose(got, ref["values"], atol=ref["atol"], rtol=ref["rtol"],
                               err_msg=buffer["name"])
