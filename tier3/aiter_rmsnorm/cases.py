"""Expand the manifest to sweep TSV or the C++ case table."""
import itertools
import json
from pathlib import Path
import sys

manifest = json.loads(Path(__file__).with_name("params.json").read_text())
params = [manifest["scaling_param"]] + [
    p for p in manifest["non_scaling_params"] if p["name"] != "vector_add_warmup"]
fields = tuple(p["name"] for p in params)
rows = list(itertools.product(*(p["values"] for p in params)))
if len(rows) != len(set(rows)) or len(rows) != 544:
    raise ValueError("expected 544 unique configurations")


if __name__ == "__main__":
    if sys.argv[1:] == ["--header"]:
        for row in rows:
            print("{" + ", ".join(map(json.dumps, row)) + "},")
    elif not sys.argv[1:]:
        for row in [fields, *rows]:
            print(*row, sep="\t")
    else:
        sys.exit("usage: cases.py [--header]")
