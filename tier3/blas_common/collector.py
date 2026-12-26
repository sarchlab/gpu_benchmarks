"""Validate BLAS sweep markers and retain each physical dispatch from a rocprofv3 trace."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd


def read_plan(path, fields, rows):
    allowed = {"\t".join(map(str, row)): dict(zip(fields, row)) for row in rows}
    header, *lines = path.read_text().splitlines()
    if header != "\t".join(fields) or not lines or len(set(lines)) != len(lines):
        raise ValueError("expected a nonempty subset of cases.py TSV without duplicates")
    return [allowed[line] for line in lines]


def check_log(path, plan, repeats, api, coverage):
    events = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    warmup = None
    for case in plan:
        info = next(events, {})
        if info.get("type") != "info" or not case.items() <= info.items():
            raise ValueError(f"wrong or missing case header for {case}")
        for i in range(repeats):
            event = next(events, {})
            params = event.get("params", {})
            if warmup is None:
                warmup = params.get("vector_add_warmup")
            if (event.get("type") != "kernel" or event.get("name") != api(case)
                    or event.get("iter") != i or not case.items() <= params.items()
                    or params.get("verification") != coverage
                    or not isinstance(warmup, bool) or params.get("vector_add_warmup") is not warmup):
                raise ValueError(f"failed, missing or unverified repetition {i+1} for {case}")
    if next(events, None) is not None:
        raise ValueError("unexpected extra log events")
    return warmup


def groups(trace, *, warmup=False, allow_overlap=False):
    # CSV records can arrive out of order. This workload uses one GPU and stream.
    with trace.open(newline="") as file:
        records = sorted(csv.DictReader(file), key=lambda row: int(row["Dispatch_Id"]))
    marker = None
    last = None
    warm = None
    launches = []
    for row in records:
        kernel = row["Kernel_Name"]
        name = kernel.split("(")[0]
        start, end = amd.order(row)
        dispatch = int(row["Dispatch_Id"])
        if not kernel or start >= end or (last is not None and dispatch == last):
            raise ValueError(f"invalid dispatch {dispatch}")
        last = dispatch
        agent = row["Agent_Id"]
        if name == "bench_warmer_kernel":
            if not warmup or marker is not None:
                raise ValueError("unexpected warmer")
            warm = (agent, end)
        elif name == "lt_begin":
            if marker is not None or (warmup and (not warm or warm[0] != agent or warm[1] > start)):
                raise ValueError(f"bad begin marker or absent warmer at {dispatch}")
            marker = (agent, row["Queue_Id"])
            previous_start = latest_end = end
            launches = []
        elif marker is not None:
            # MIOpen may overlap same-queue transpose dispatches. All targets
            # still start in order after the begin marker, and the end marker
            # must start after every target has completed.
            lower_bound = previous_start if allow_overlap and name != "lt_end" else latest_end
            if marker != (agent, row["Queue_Id"]) or start < lower_bound:
                raise ValueError(f"mixed GPU queues or invalid dispatch order at {dispatch}")
            previous_start = start
            latest_end = max(latest_end, end)
            if name == "lt_end":
                if not launches:
                    raise ValueError("no dispatch inside markers")
                yield launches, (launches[0]["start_ns"] - warm[1] if warmup and "start_ns" in launches[0] else None)
                marker = warm = None
            else:
                dims = [int(row[f"{axis}_Size_{xyz}"]) for axis in ("Grid", "Workgroup")
                        for xyz in "XYZ"]
                if min(dims) <= 0:
                    raise ValueError(f"invalid geometry at {dispatch}")
                launches.append(dict(kernel=kernel, **amd.timing(row),
                                     grid=dims[:3], workgroup=dims[3:]))
        elif name == "lt_end":
            raise ValueError("orphan end marker")
        else:
            warm = None
    if marker is not None or warm:
        raise ValueError("incomplete final sample")


def collect(trace, stdout, plan, repeats, gaps_path=None, *, fields, api, coverage,
            allow_overlap=False):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    warmup = check_log(stdout, plan, repeats, api, coverage)
    samples = groups(trace, warmup=warmup, allow_overlap=allow_overlap)
    result = []
    gaps = []
    for case in plan:
        signature = None
        for rep in range(1, repeats+1):
            sample = next(samples, None)
            if not sample:
                raise ValueError(f"missing sample {rep} for {case}")
            sample, gap = sample
            if warmup:
                gaps.append(dict(case, repetition=rep, gap_ns=gap))
            current = [(s["kernel"], s["grid"], s["workgroup"], amd.identity(s)) for s in sample]
            if signature is not None and current != signature:
                raise ValueError(f"dispatch sequence changed for {case}")
            signature = current
            for launch, row in enumerate(sample, 1):
                result.append(dict(case, vector_add_warmup=warmup, repetition=rep, launch=launch, **row))
    if next(samples, None):
        raise ValueError("extra samples in trace")
    if gaps_path:
        with gaps_path.open("w", newline="") as out:
            writer = csv.DictWriter(out, [*fields, "repetition", "gap_ns"])
            writer.writeheader()
            writer.writerows(gaps)
    return result


def cli(read_plan, collect):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--stdout", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--gaps", type=Path, help="CSV of warmer end to first target start in ns")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    try:
        for record in collect(args.trace, args.stdout, read_plan(args.plan), args.repeats, args.gaps):
            print(json.dumps(record))
    except (ValueError, OSError, KeyError) as error:
        sys.exit(f"invalid BLAS sweep: {error}")
