"""Run from a workload directory to print its sweep plan or C++ case table."""
import itertools
import json
from pathlib import Path
import sys


def inputs():
    manifest = json.loads(Path("params.json").read_text())
    params = [manifest["scaling_param"]] + [
        p for p in manifest["non_scaling_params"] if p["name"] != "vector_add_warmup"]
    fields = tuple(p["name"] for p in params)
    rows = list(itertools.product(*(p["values"] for p in params)))
    expected = {"aiter_rope": 84, "aiter_silu_and_mul": 84,
                "aiter_flash_attention": 36, "aiter_paged_attention": 48,
                "aiter_per_token_quant": 72, "aiter_moe_topk": 24}
    if len(rows) != len(set(rows)) or len(rows) != expected[manifest["benchmark"]]:
        raise ValueError("unexpected case count or duplicate configurations")
    return manifest["benchmark"], fields, rows


if __name__ == "__main__":
    _, fields, rows = inputs()
    if sys.argv[1:] == ["--header"]:
        for row in rows:
            print("{" + ", ".join(map(json.dumps, row)) + "},")
    elif not sys.argv[1:]:
        for row in [fields, *rows]:
            print(*row, sep="\t")
    else:
        sys.exit("usage: cases.py [--header]")
