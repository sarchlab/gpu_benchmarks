"""Canonical case keys and model configurations for both native inference suites."""
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Model:
    benchmark: str
    size: int
    dim: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    vocab: int
    limit: int
    theta: int = 10000

    @property
    def head_dim(self):
        return self.dim // self.heads

    @property
    def kv_dim(self):
        return self.kv_heads * self.head_dim


MODELS = {m.size: m for m in (
    Model("tinystories_inference", 260000, 64, 172, 5, 8, 4, 512, 512),
    Model("tinystories_inference", 15000000, 288, 768, 6, 6, 6, 32000, 256),
    Model("tinystories_inference", 42000000, 512, 1376, 8, 8, 8, 32000, 1024),
    Model("tinystories_inference", 110000000, 768, 2048, 12, 12, 12, 32000, 1024),
    Model("smollm2_inference", 135000000, 576, 1536, 30, 9, 3, 49152, 8192, 100000),
    Model("smollm2_inference", 360000000, 960, 2560, 32, 15, 5, 49152, 8192, 100000),
)}


def cases():
    i = 0
    for benchmark in ("tinystories_inference", "smollm2_inference"):
        spec = json.loads((HERE.parent / benchmark / "params.json").read_text())
        axes = [spec["scaling_param"]] + [
            p for p in spec["non_scaling_params"] if p["name"] != "vector_add_warmup"]
        for values in product(*(p["values"] for p in axes)):
            key = {p["name"]: value for p, value in zip(axes, values)}
            if not any(all(key[k] in vals for k, vals in group.items())
                       for group in spec.get("sweep_groups", [{}])):
                continue
            model = MODELS[key["model_size"]]
            remaining = model.limit - key["context"]
            if remaining < 0 or model.benchmark != benchmark:
                raise ValueError(f"invalid manifest combination {key}")
            yield dict(id=i, benchmark=benchmark, **key, generated=min(8, remaining+1),
                       vocab=model.vocab)
            i += 1


def selection(ids):
    result = [c for c in cases() if ids is None or c["id"] in ids]
    if not result or (ids is not None and len(result) != len(ids)):
        raise ValueError("invalid or duplicate case IDs")
    return result


if __name__ == "__main__":
    for case in cases():
        print(json.dumps(case))
