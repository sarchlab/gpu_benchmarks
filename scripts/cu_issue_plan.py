#!/usr/bin/env python3
"""Emit the three CU issue sweeps as JSON lines, one timed dispatch per row."""
import argparse
import itertools
import json
from pathlib import Path

if __package__:
    from .mi300x_selection import select_cases
else:
    from mi300x_selection import select_cases

ROOT = Path(__file__).resolve().parents[1]


def cases(warmup="false"):
    for family in ("cu_loop", "cu_grid", "cu_vmem"):
        directory = Path("tier1", family, "hip")
        manifest = json.loads((ROOT / directory / "params.json").read_text())
        axes = [*manifest["non_scaling_params"], manifest["scaling_param"]]
        dims = [a["values"] if a["name"] != "vector_add_warmup" else [warmup] for a in axes]
        for values in itertools.product(*dims):
            params = dict(zip([a["name"] for a in axes], values))
            if family == "cu_vmem":
                k = params["shape"].split("_")[0]
                symbol = f"{family}_{params['operation']}_{k}"
            else:
                symbol = f"{family}_{params['program']}"
            yield {"benchmark": family, "executable": str(directory / family), "symbol": symbol,
                   "params": params, "env": {"BENCH_PARAM_" + k: str(v) for k, v in params.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-add-warmup", choices=("true", "false"), default="false")
    parser.add_argument("--full", action="store_true", help="emit every CU issue configuration")
    args = parser.parse_args()
    for row in select_cases(cases(args.vector_add_warmup), full=args.full):
        print(json.dumps(row, separators=(",", ":")))
