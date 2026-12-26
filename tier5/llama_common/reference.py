"""CPU correctness oracle for one sequence, independently of the launch graph."""
import argparse
import json
from pathlib import Path

import ml_dtypes
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import MODELS, selection


def predict(bundle, case, sequence=0, trace=False):
    m = MODELS[case["model_size"]]
    precision = case["precision"]
    fp8 = precision == "fp8"
    dt = np.float16 if precision == "fp16" else ml_dtypes.bfloat16
    prompt = bundle/"inputs"/f"prompt.{m.vocab}.{case['batch']}.{case['context']}.bin"
    tokens = np.fromfile(prompt, dtype="<i4").reshape(case["batch"], -1)[sequence]
    path = bundle/"inputs"/f"{m.size}.{precision}.bin"
    offsets = json.loads(path.with_suffix(".json").read_text())["offsets"]
    weights = np.memmap(path, mode="r", dtype=np.uint8)
    d, h, kv = m.dim, m.hidden, m.kv_dim
    cols = m.head_dim
    cache = {}
    outputs, maxima = [], []

    def read(name, shape, dtype=dt):
        return np.ndarray(shape, dtype=dtype, buffer=weights, offset=offsets[name]).astype(np.float32)

    def store(x, label=None):
        result = x.astype(dt).astype(np.float32)
        if trace and label is not None:
            print(step, layer, label, result.shape, result.reshape(len(result), -1)[-1, :8],
                  "rms", np.sqrt(np.mean(result**2)))
        return result

    def linear(x, name, n):
        key = prefix + name
        shape = (n, x.shape[1])
        if fp8:
            scale = np.maximum(np.abs(x).max(axis=1, keepdims=True), np.float32(1e-12)) / amd.fp8_max()
            quantized = (x/scale).astype(amd.fp8_dtype()).astype(np.float32)
            weight = read(key, shape, amd.fp8_dtype())
            return store((quantized @ weight.T) * (scale * read(key+".scale", (n,), np.float32)), name)
        return store(x @ read(key, shape).T, name)

    def norm(x, name):
        return store(x * (1 / np.sqrt((x*x).mean(axis=1, keepdims=True) + 1e-5))
                     * read(prefix+name, (d,)), name)

    def rotate(x, name):
        x = x.reshape(len(x), -1, cols)
        pairs = x[:, :, ::2] + 1j*x[:, :, 1::2]
        angle = positions[:, None] / m.theta ** (np.arange(0, cols, 2)/cols)
        z = pairs*np.exp(1j*angle[:, None, :])
        return store(np.stack((z.real, z.imag), axis=-1).reshape(x.shape), name)

    embed = read("embed", (m.vocab, d))
    for step in range(case["generated"]):
        start = 0 if step == 0 else case["context"]+step-1
        positions = np.arange(start, start+len(tokens))
        x = embed[tokens]
        for layer in range(m.layers):
            prefix = f"{layer}."
            z = linear(norm(x, "attn_norm"), "qkv", d+2*kv)
            q, k, v = np.split(z, (d, d+kv), axis=1)
            q, k = rotate(q, "q"), rotate(k, "k")
            v = v.reshape(len(v), m.kv_heads, cols)
            if step:
                old_k, old_v = cache[layer]
                k, v = np.concatenate((old_k, k)), np.concatenate((old_v, v))
            cache[layer] = k, v
            index = np.arange(m.heads)//(m.heads//m.kv_heads)
            scores = np.einsum("qhd,khd->hqk", q, k[:, index, :])/np.float32(np.sqrt(cols))
            scores[:, positions[:, None] < np.arange(len(k))] = -np.inf
            prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
            values = np.einsum("hqk,khd->qhd", store(prob)/prob.sum(axis=-1, keepdims=True),
                               v[:, index, :])
            attn = store(values.reshape(len(x), d), "attention")
            x = store(x + linear(attn, "o", d), "attn_residual")
            gate, up = np.split(linear(norm(x, "ffn_norm"), "gate_up", 2*h), 2, axis=1)
            hidden = store((gate/(1+np.exp(-gate))) * up, "hidden")
            x = store(x + linear(hidden, "down", d), "ffn_residual")
        prefix = ""
        scores = linear(norm(x[-1:], "norm"), "head", m.vocab)
        tokens = scores.argmax(axis=1)
        outputs.append(int(tokens[0]))
        maxima.append(float(scores.max()))
    return dict(tokens=outputs, maxima=maxima)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--ids", type=int, nargs="+", required=True)
    ap.add_argument("--sequence", type=int, default=0)
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()
    for c in selection(args.ids):
        print(json.dumps(dict(id=c["id"], sequence=args.sequence,
                              **predict(args.bundle, c, args.sequence, args.trace))))
