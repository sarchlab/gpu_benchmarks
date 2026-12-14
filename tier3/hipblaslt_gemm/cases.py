"""Expand the manifest to a hardware sweep TSV or an embedded C++ case list."""
import itertools
import json
from pathlib import Path
import sys

fields = ("size", "shape", "dtype", "transpose", "epilogue", "batch_count")
groups = json.loads(Path(__file__).with_name("params.json").read_text())["sweep_groups"]
rows = [row for group in groups for row in itertools.product(*(group[f] for f in fields))]
if len(rows) != len(set(rows)) or len(rows) != 980:
    sys.exit("expected 980 unique configurations")


def main():
    if sys.argv[1:] == ["--header"]:
        for row in rows:
            print("{" + ", ".join(map(json.dumps, row)) + "},")
    elif not sys.argv[1:]:
        for row in [fields, *rows]:
            print(*row, sep="\t")
    else:
        sys.exit("usage: cases.py [--header]")


if __name__ == "__main__":
    main()
