"""Verify upstream checkpoints, pack tied LLaMA weights and pretokenize prompts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
from urllib.request import urlopen

import ml_dtypes
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import HERE, MODELS, selection

TINY = "https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/"
SMALL = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/"
LARGE = "https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/f8027fd0eaeea54caa13c31d31b9fdc459c38b49/"
CHECKPOINTS = {
    260000: (TINY + "stories260K/stories260K.bin", "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"),
    15000000: (TINY + "stories15M.bin", "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a"),
    42000000: (TINY + "stories42M.bin", "9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b"),
    110000000: (TINY + "stories110M.bin", "515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24"),
    135000000: (SMALL + "model.safetensors", "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"),
    360000000: (LARGE + "model.safetensors", "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f"),
}
TOKENIZERS = {
    512: (TINY + "stories260K/tok512.model", "dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5"),
    32000: ("https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.model",
            "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"),
    49152: (SMALL + "tokenizer.json", "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
}


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def fetch(cache, source):
    url, expected = source
    path = cache / expected
    if path.exists() and digest(path) == expected:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            with urlopen(url, timeout=120) as src:
                for part in iter(lambda: src.read(1 << 20), b""):
                    tmp.write(part)
            tmp.flush()
            if digest(temp) != expected:
                raise ValueError(f"unexpected SHA-256 for {url}")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def tiny(path, m):
    # llama2.c v0 files contain seven int32 dimensions followed by FP32 arrays
    # grouped by operation across layers, then legacy RoPE tables.
    data = np.memmap(path, dtype="<f4", mode="r")
    d, h, k, n = m.dim, m.hidden, m.kv_dim, m.layers
    if tuple(data[:7].view("<i4")) != (d, h, n, m.heads, m.kv_heads, m.vocab, m.limit):
        raise ValueError("unexpected checkpoint dimensions or untied embeddings")
    start = 7

    def take(*shape):
        nonlocal start
        end = start + int(np.prod(shape))
        result = data[start:end].reshape(shape)
        start = end
        return result

    weights = dict(embed=take(m.vocab, d), attn_norm=take(n, d), q=take(n, d, d),
                   k=take(n, k, d), v=take(n, k, d), o=take(n, d, d),
                   ffn_norm=take(n, d), gate=take(n, h, d), down=take(n, d, h),
                   up=take(n, h, d), norm=take(d))
    if start + m.limit*m.head_dim != data.size:
        raise ValueError("invalid legacy rotary table length")
    return weights


def smol(path, m):
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    data = np.memmap(path, dtype=ml_dtypes.bfloat16, mode="r", offset=8+length)

    def tensor(name, *shape):
        item = header.pop("model." + name + ".weight")
        start, end = item["data_offsets"]
        if item["shape"] != list(shape) or item["dtype"] != "BF16":
            raise ValueError(f"unexpected tensor metadata for {name}")
        return data[start//2:end//2].reshape(shape)

    d, h, k = m.dim, m.hidden, m.kv_dim
    weights = dict(embed=tensor("embed_tokens", m.vocab, d), norm=tensor("norm", d))
    fields = dict(attn_norm=("input_layernorm", d), ffn_norm=("post_attention_layernorm", d),
                  q=("self_attn.q_proj", d, d), k=("self_attn.k_proj", k, d),
                  v=("self_attn.v_proj", k, d), o=("self_attn.o_proj", d, d),
                  gate=("mlp.gate_proj", h, d), up=("mlp.up_proj", h, d),
                  down=("mlp.down_proj", d, h))
    for name, (op, *shape) in fields.items():
        weights[name] = [tensor(f"layers.{i}.{op}", *shape) for i in range(m.layers)]
    if set(header) - {"__metadata__"}:
        raise ValueError("unexpected SmolLM2 weights")
    return weights


def pack(dest, model, precision, weights):
    dtype = np.float16 if precision == "fp16" else ml_dtypes.bfloat16
    offsets = {}
    with dest.open("wb") as out:
        def write(name, x, target=dtype):
            out.write(bytes(-out.tell() % 256))
            offsets[name] = out.tell()
            x.astype(target, order="C", copy=False).tofile(out)

        def linear(name, w):
            if precision != "fp8":
                write(name, w)
                return
            # Per-output-channel symmetric E4M3 at the target format’s finite limit.
            w = w.astype(np.float32)
            scale = np.maximum(np.abs(w).max(axis=1), np.float32(1e-12)) / np.float32(amd.fp8_max())
            write(name + ".scale", scale, np.float32)
            write(name, w / scale[:, None], amd.fp8_dtype())

        def rotary(x):
            if model.benchmark == "tinystories_inference":
                return x
            # Transformers rotates the two half-heads. Interleave the Q/K rows
            # once here so both checkpoints use adjacent pairs on the GPU.
            return x.reshape(-1, 2, model.head_dim//2, model.dim).swapaxes(1, 2).reshape(x.shape)

        write("embed", weights["embed"])
        write("norm", weights["norm"])
        if precision == "fp8":
            linear("head", weights["embed"])
        else:
            offsets["head"] = offsets["embed"]
        for i in range(model.layers):
            p = str(i) + "."
            for key in ("attn_norm", "ffn_norm"):
                write(p + key, weights[key][i])
            linear(p + "qkv", np.concatenate((rotary(weights["q"][i]), rotary(weights["k"][i]),
                                              weights["v"][i])))
            linear(p + "o", weights["o"][i])
            linear(p + "gate_up", np.concatenate((weights["gate"][i], weights["up"][i])))
            linear(p + "down", weights["down"][i])
        # Leave space for masked last-K-tile loads by the aligned Tensile kernels.
        out.write(bytes(4096))
    return offsets


def pretokenize(cache, vocab):
    source = fetch(cache, TOKENIZERS[vocab])
    text = (HERE / "prompts.txt").read_text()
    if vocab == 49152:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(source))
        ids = tokenizer.encode(text * 16, add_special_tokens=False).ids
        bos = 0
    else:
        from sentencepiece import SentencePieceProcessor
        tokenizer = SentencePieceProcessor(model_file=str(source))
        ids, bos = tokenizer.encode(text * 16), tokenizer.bos_id()
    if len(ids) < 2048 or min(ids) < 0 or max(ids) >= vocab or not 0 <= bos < vocab:
        raise ValueError("invalid tokenized prompt")
    # Different contiguous excerpts for each batch element, identical prefixes
    # across context lengths and across models sharing a vocabulary.
    return np.array([[bos] + ids[13*i:13*i+1023] for i in range(64)], dtype="<i4")


def prepare(bundle, cache, selected):
    folder = bundle / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    prompts = {}
    for size, precision in sorted({(c["model_size"], c["precision"]) for c in selected}):
        model = MODELS[size]
        path = fetch(cache, CHECKPOINTS[size])
        load = tiny if model.benchmark == "tinystories_inference" else smol
        output = folder / f"{size}.{precision}.bin"
        offsets = pack(output, model, precision, load(path, model))
        meta = dict(arch=amd.target(), offsets=offsets, sha256=digest(output), bytes=output.stat().st_size)
        output.with_suffix(".json").write_text(json.dumps(meta, sort_keys=True))
        print(output, meta["sha256"], flush=True)
        if model.vocab not in prompts:
            prompts[model.vocab] = pretokenize(cache, model.vocab)
    for case in selected:
        b, c, v = case["batch"], case["context"], case["vocab"]
        prompts[v][:b, :c].tofile(folder / f"prompt.{v}.{b}.{c}.bin")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path.home()/".cache"/"gpubench"/"llama")
    ap.add_argument("--ids", nargs="+", type=int)
    args = ap.parse_args()
    prepare(args.bundle, args.cache, selection(args.ids))
