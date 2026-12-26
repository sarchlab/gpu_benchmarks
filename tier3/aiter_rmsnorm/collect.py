"""Validate AITER sweep and rocprofv3 identity, geometry, warmup and output checks."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import fields, rows


def read_plan(path):
    allowed = {"\t".join(map(str, row)): dict(zip(fields, row)) for row in rows}
    header, *lines = path.read_text().splitlines()
    if header != "\t".join(fields) or not lines or len(set(lines)) != len(lines):
        raise ValueError("expected nonempty cases.py TSV without duplicates")
    return [allowed[line] for line in lines]


def geometry(case):
    # Mirror aiter::pick_dims. Both the trace and MGPUSim use threads for the grid.
    hidden, count = case["hidden"], case["rows"]
    vectors = hidden // 8 if hidden % 8 == 0 else hidden
    threads = 64
    while threads < (vectors + 1) // 2 and threads < 256:
        threads *= 2
    packed = min(count, (1024 if count < 256 else 256) // threads)
    blocks = (count + packed - 1) // packed
    return [blocks * threads, packed, 1], [threads, packed, 1]


def validate_dispatch(row, case):
    symbol = row["Kernel_Name"]
    scalar = r"(?:_Float16|__fp16|half)" if case["dtype"] == "fp16" else r"(?:__bf16|std::bfloat16_t)"
    width = 8 if case["hidden"] % 8 == 0 else 1
    oop = "true" if case["mode"] == "add" else "false"
    pattern = rf"aiter::rmsnorm_opus_kernel<aiter::rmsnorm_opus_traits<{scalar},{width},false>,{oop}>"
    if not re.search(pattern, symbol.replace(" ", "")):
        raise ValueError(f"unexpected AITER specialization {symbol} for {case}")
    grid, workgroup = geometry(case)
    for axis, expected in [("Grid", grid), ("Workgroup", workgroup)]:
        if [int(row[f"{axis}_Size_{xyz}"]) for xyz in "XYZ"] != expected:
            raise ValueError(f"unexpected {axis} for {case}")
    return dict(kernel=symbol, grid=grid, workgroup=workgroup)


def targets(trace, warmup):
    with trace.open(newline="") as source:
        records = sorted(csv.DictReader(source), key=lambda row: int(row["Dispatch_Id"]))
    last = warm = None
    for row in records:
        name = row["Kernel_Name"]
        dispatch = int(row["Dispatch_Id"])
        start, end = amd.order(row)
        if not name or start >= end or dispatch == last:
            raise ValueError(f"invalid dispatch {dispatch}")
        last = dispatch
        if name.split("(")[0] == "bench_warmer_kernel":
            if not warmup:
                raise ValueError(f"unexpected warmer at {dispatch}")
            warm = (row["Agent_Id"], end)
        elif "rmsnorm_opus_kernel" in name:
            if warmup and (not warm or row["Agent_Id"] != warm[0] or start < warm[1]):
                raise ValueError(f"absent or incomplete same-device warmer at {dispatch}")
            yield row, start, end
            warm = None
        else:
            # Initialization and copies may dispatch their own kernels.
            if warm:
                raise ValueError(f"unexpected dispatch after warmer: {name}")
    if warm:
        raise ValueError("warmer without final target")


def collect(trace, stdout, plan, repeats):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    events = (json.loads(line) for line in stdout.read_text().splitlines() if line.strip())
    samples = None
    result = []
    for case in plan:
        verification = "full" if case["rows"] * case["hidden"] <= 4096 else "sampled"
        previous = None
        for i in range(repeats):
            event = next(events, {})
            params = event.get("params", {})
            if samples is None:
                warmup = params.get("vector_add_warmup")
                samples = targets(trace, warmup)
            if (event.get("type") != "kernel" or event.get("name") != "aiter_rmsnorm"
                    or event.get("iter") != i or not case.items() <= params.items()
                    or params.get("verification") != verification
                    or not isinstance(warmup, bool) or params.get("vector_add_warmup") is not warmup):
                raise ValueError(f"bad or missing host record for {case} repetition {i+1}")
            sample = next(samples, None)
            if not sample:
                raise ValueError(f"missing dispatch for {case} repetition {i+1}")
            row, start, end = sample
            signature = dict(validate_dispatch(row, case), **amd.identity(amd.timing(row)))
            if previous and signature != previous:
                raise ValueError(f"dispatch changed within {case}")
            previous = signature
            result.append(dict(case, vector_add_warmup=warmup, repetition=i+1, launch=1,
                               **{**signature, **amd.timing(row)}))
    if samples is None or next(events, None) is not None or next(samples, None) is not None:
        raise ValueError("extra samples")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--stdout", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    try:
        for record in collect(args.trace, args.stdout, read_plan(args.plan), args.repeats):
            print(json.dumps(record))
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f"invalid aiter_rmsnorm sweep: {error}")
