"""Pair verified rocSPARSE calls with their kernels and separate runtime copies."""
import argparse
from functools import partial
from itertools import groupby
import json
from pathlib import Path
import sys

from cases import fields, rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blas_common"))
import collector


def api(case):
    if case["operation"] == "spgemm_numeric":
        return "rocsparse_spgemm"
    return "rocsparse_" + case["operation"]


read_plan = partial(collector.read_plan, fields=fields, rows=rows)


def split_dispatches(records):
    """Keep all operator kernels and separate only the known SpGEMM prefix."""
    operators, runtime = [], []
    for _, group in groupby(records, key=lambda r: tuple(r[k] for k in (*fields, "repetition"))):
        sample = list(group)
        first = sample[0]
        if first["operation"] == "spgemm_numeric" and first["kernel"] == "__amd_rocclr_copyBuffer":
            if len(sample) < 2 or "csrgemm_numeric" not in sample[1]["kernel"]:
                raise ValueError("expected CSR numeric kernel after the group-size copy")
            runtime.append(sample.pop(0))
        for launch, record in enumerate(sample, 1):
            if record["kernel"].startswith("__amd_rocclr_"):
                raise ValueError(f"unexpected runtime dispatch {record['kernel']}")
            operators.append(dict(record, launch=launch))
    return operators, runtime


def collect(trace, stdout, plan, repeats, gaps_path=None, runtime_path=None):
    records = collector.collect(trace, stdout, plan, repeats, gaps_path,
                                fields=fields, api=api, coverage="full")
    operators, runtime = split_dispatches(records)
    if runtime and not runtime_path:
        raise ValueError("supply --runtime to archive the SpGEMM group-size copies")
    if runtime_path:
        runtime_path.write_text("".join(json.dumps(row)+"\n" for row in runtime))
    return operators


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--stdout", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, help="separate runtime copy dispatches (JSONL)")
    parser.add_argument("--gaps", type=Path, help="CSV of warmer end to first enclosed dispatch in ns")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    try:
        for row in collect(args.trace, args.stdout, read_plan(args.plan), args.repeats,
                           args.gaps, args.runtime):
            print(json.dumps(row))
    except (ValueError, OSError, KeyError) as error:
        sys.exit(f"invalid rocSPARSE sweep: {error}")
