#!/usr/bin/env python3
"""Build a MGPUSim calibration reference from fresh ROCm dispatch timings.

An existing reference supplies the simulator sample, command-line arguments and
expected dispatch signatures. Nothing in its timing column is reused.
"""
import argparse
import csv
import gzip
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median

LEGACY = {
    "strided_access": "strided_read", "strided_store": "strided_write",
    "cache_latency": "pointer_chasing_scalar", "cache_latency_vector": "pointer_chasing_vector",
    "vmem_group": "grouped_memory_access",
}
DIMS = [f"{kind}_Size_{axis}" for kind in ("Grid", "Workgroup") for axis in "XYZ"]


def key(name, axis, x, params):
    params = dict(params)
    params.pop("vector_add_warmup", None)  # fixed collection control
    if params.get("sweep") == "cache_lines" and name in ("strided_access", "strided_store", "strided_read", "strided_write"):
        del params["sweep"]  # MGPUSim panel label, not a hardware parameter
    return LEGACY.get(name, name), axis, x, tuple(sorted(params.items()))


def read_dispatches(directory, run, expected, benchmark):
    # Only target symbols in the simulation template are measured. Copies,
    # warming, setup and all other original events remain available in the CSVs.
    symbols = {entry[0] for entry in expected}
    events = []
    queues = set()
    for path in run["traces"]:
        with (directory / run["trace_dir"] / path).open(newline="") as f:
            for row in csv.DictReader(f):
                name = row["Kernel_Name"]
                if name not in symbols:
                    # Some reference producers stored the symbol without its
                    # argument list. Preserve namespaces; never substring-match.
                    name = name.partition("(")[0]
                    if name not in symbols:
                        continue
                start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
                if end <= start:
                    raise ValueError("invalid target dispatch timestamps")
                queues.add((path, row["Agent_Id"], row["Queue_Id"]))
                events.append((int(row["Dispatch_Id"]), [name, *(int(row[k]) for k in DIMS)], end-start))
    if len(queues) > 1 or len({e[0] for e in events}) != len(events):
        raise ValueError(f"ambiguous dispatch order across files/agents/queues or repeated IDs in {run['trace_dir']}")
    # Kernel start timestamps can be inverted even for adjacent submissions in
    # a single queue. The simulator trace is ordered by dispatch, not by start.
    events.sort(key=lambda event: event[0])
    if benchmark in ("pointer_chasing_scalar", "pointer_chasing_vector") and len(expected) == 1:
        # Same-symbol first dispatch primes the pointer chain. Validate both.
        if [e[1] for e in events] != [expected[0], expected[0]]:
            raise ValueError("expected a pointer-chain primer followed by one measured launch")
        events = events[1:]
    if [e[1] for e in events] != expected:
        raise ValueError(f"dispatch signature mismatch in {run['trace_dir']}: "
                         f"expected {len(expected)} launches, observed {len(events)}")
    return [e[2] for e in events]


def export(collection, templates):
    info = json.loads((collection / "collection.json").read_text())
    if info["schema_version"] != 1:
        raise ValueError("unsupported dispatch collection schema")
    configs = {}
    for c in json.loads((collection / "plan.json").read_text()):
        k = key(c["benchmark"], c["axis"], c["x"], c["parameters"])
        if k in configs:
            raise ValueError(f"duplicate physical configuration {k}")
        configs[k] = c["case"]
    reps = defaultdict(dict)
    with (collection / "runs.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            case = reps[r["case"]]
            if r["rep"] in case:
                raise ValueError(f"duplicate repetition {r['case']}/{r['rep']}")
            case[r["rep"]] = r

    matched, uncollected, incomplete = set(), 0, set()
    output = []
    for path in templates:
        with gzip.open(path, "rt") as f:
            series = json.load(f)["series"]
        for s in series:
            cases = []
            for old in s["cases"]:
                params = {**s["parameters"], **old.get("parameters", {})}
                k = key(s["benchmark"], s["axis"], old["x"], params)
                if k not in configs:
                    uncollected += 1
                    continue
                cid = configs[k]
                matched.add(cid)
                runs = reps.get(cid, {})
                if set(runs) != set(range(1, info["repetitions"]+1)) or any(r["status"] != "ok" for r in runs.values()):
                    incomplete.add(cid)
                    continue
                expected = [launch[:-1] for launch in old["launches"]]
                if not expected:
                    raise ValueError(f"case {cid} has no expected launches")
                traces = [read_dispatches(collection, r, expected, k[0]) for r in runs.values()]
                identity = {field: old[field] for field in ("case", "x", "args", "parameters") if field in old}
                cases.append({**identity, "repetitions": len(traces),
                              "launches": [[*sig, median(times)] for sig, times in zip(expected, zip(*traces))]})
            if cases:
                identity = {field: s[field] for field in ("kind", "sample", "benchmark", "axis", "parameters")}
                output.append({**identity, "cases": cases})
    print(f"{len(matched)} matched configurations, {len(incomplete)} incomplete, "
          f"{len(configs)-len(matched)} hardware configurations without a template; "
          f"{uncollected} template cases outside this collection", file=sys.stderr)
    if not output:
        raise ValueError("no complete matching configurations")
    return {**info, "incomplete_cases": sorted(incomplete), "series": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("--template", type=Path, action="append", required=True,
                        help="Existing MGPUSim reference .json.gz; repeat for multiple source files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.collection, args.template)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        tmp.write(gzip.compress(json.dumps(result, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    os.replace(tmp.name, args.output)


if __name__ == "__main__":
    main()
