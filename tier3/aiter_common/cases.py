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
    if len(rows) != len(set(rows)) or len(rows) != 84:
        raise ValueError("expected 84 unique configurations")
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
