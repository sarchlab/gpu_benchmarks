"""Expand the manifest to a hardware sweep TSV or an embedded C++ case list."""
import itertools
import json
from pathlib import Path
import sys


def load(source, fields, count):
    groups = json.loads(Path(source).with_name("params.json").read_text())["sweep_groups"]
    rows = [row for group in groups for row in itertools.product(*(group[f] for f in fields))]
    if len(rows) != len(set(rows)) or len(rows) != count:
        sys.exit(f"expected {count} unique configurations")
    return rows


def emit(fields, rows):
    if sys.argv[1:] == ["--header"]:
        for row in rows:
            print("{" + ", ".join(map(json.dumps, row)) + "},")
    elif not sys.argv[1:]:
        for row in [fields, *rows]:
            print(*row, sep="\t")
    else:
        sys.exit("usage: cases.py [--header]")
