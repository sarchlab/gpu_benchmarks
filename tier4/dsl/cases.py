"""Deterministic identities for the ROCm DSL sweep. Print JSONL without a GPU."""
import itertools
import json
from pathlib import Path

MANIFEST = Path(__file__).with_name("params.json")


def cases():
    count = 0
    for group in json.loads(MANIFEST.read_text())["sweep_groups"]:
        # Keep consecutive sizes in the same series. Ignore inapplicable axes.
        fields = sorted(set(group) - {"size"})
        for values in itertools.product(*(group[name] for name in fields)):
            params = dict(zip(fields, values))
            op, dsl = params.pop("op"), params.pop("dsl")
            params = {k: v for k, v in params.items() if v not in (0, "-")}
            for size in group["size"]:
                yield dict(id=count, op=op, dsl=dsl, size=size, params=params)
                count += 1


def dimensions(case):
    """Return M,N,K for ordinary, pipelined, FP8 and split-K GEMMs."""
    size, p = case["size"], case["params"]
    if case["op"] == "split_k":
        return p["mn"], p["mn"], size
    n, k = {
        "square": (size, size), "projection": (4096, 4096), "qkv": (12288, 4096),
        "ffn_up": (11008, 4096), "ffn_down": (4096, 11008),
    }[p.get("shape", "square")]
    return size, n, k


if __name__ == "__main__":
    for case in cases():
        print(json.dumps(case, sort_keys=True))
