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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common_python"))
import amd_dispatch as amd
from statistics import median

LEGACY = {
    "strided_access": "strided_read", "strided_store": "strided_write",
    "cache_latency": "pointer_chasing_scalar", "cache_latency_vector": "pointer_chasing_vector",
    "vmem_group": "grouped_memory_access",
}
DIMS = [f"{kind}_Size_{axis}" for kind in ("Grid", "Workgroup") for axis in "XYZ"]


def key(name, axis, x, params):
    params = dict(params)
    params.pop("vector_add_warmup", None)  # checked separately against measured traces
    name = LEGACY.get(name, name)
    if name == "xcd_line_handoff":
        if params.get("pattern", "line_handoff") == "line_handoff":
            for field, default in (("pattern", "line_handoff"), ("rotation", 0),
                                   ("bytes_per_wave", 4096), ("producer_op", "write")):
                if params.get(field) == default:
                    del params[field]
        elif params.get("pattern") == "block_handoff" and params.get("writers_per_line") == 1:
            del params["writers_per_line"]
        params.setdefault("consumer_op", "read")  # original read-only handoff reference
    if name == "memory_bandwidth" and isinstance(params.get("use_pinned_memory"), bool):
        params["use_pinned_memory"] = str(params["use_pinned_memory"]).lower()
    if params.get("sweep") in ("bytes", "cache_lines") and name in ("strided_read", "strided_write"):
        del params["sweep"]  # MGPUSim panel label, not a hardware parameter
    return name, axis, x, tuple(sorted(params.items()))


def read_dispatches(directory, run, expected, benchmark, parameters=None, *, replay=None):
    # Only target symbols in the simulation template are measured. Copies,
    # warming, setup and all other original events remain available in the CSVs.
    measured = expected
    if benchmark == "sequential_memory_scan":
        state = (parameters or {}).get("condition")
        # Runtime copy kernels are not scan dispatches. Only GPU writes add
        # a sequential_scan_write between the two reads.
        read, write = "sequential_scan_read", "sequential_scan_write"
        prefixes = {
            "after_h2d": [],
            "after_read": [read],
            "after_read_write": [read, write],
            "after_read_write_b": [read, write],
            "after_read_h2d_a": [read],
            "after_read_h2d_b": [read],
        }
        if state not in prefixes or expected != [["sequential_scan_read", 1, 1, 1, 1, 1, 1]]:
            raise ValueError("invalid sequential scan condition or measured launch signature")
        expected = [[name, *measured[0][1:]] for name in prefixes[state]] + measured
    symbols = {entry[0] for entry in expected}
    if benchmark == "sequential_memory_scan":
        symbols.add("sequential_scan_write")  # detect unexpected writes in read-only arms
    if benchmark == "dispatch_variants":
        # A second variant is never setup work. Reject it even when the
        # expected symbol also appears the requested number of times.
        symbols.update(("bare", "unused_args", "same_end", "cp_end", "one_read", "arg_only", "stencil2d_kernel"))
    events = []
    queues = set()
    warmers = []
    starts = []
    for path in run["traces"]:
        with (directory / run["trace_dir"] / path).open(newline="") as f:
            for row in csv.DictReader(f):
                if (replay is not None) != ("Duration_ns" in row):
                    raise ValueError("dispatch timing method differs from collection")
                name = row["Kernel_Name"]
                if name.partition("(")[0] == "bench_warmer_kernel":
                    warmers.append((path, row["Agent_Id"], amd.order(row)[1]))
                if name not in symbols:
                    # Some reference producers stored the symbol without its
                    # argument list. Preserve namespaces; never substring-match.
                    name = name.partition("(")[0]
                    if name not in symbols:
                        continue
                start, end = amd.order(row)
                if end <= start:
                    raise ValueError("invalid target dispatch timestamps")
                queues.add((path, row["Agent_Id"], row["Queue_Id"]))
                starts.append(start)
                t = amd.timing(row, True)
                events.append((int(row["Dispatch_Id"]), [name, *(int(row[k]) for k in DIMS)],
                               t["duration_ns"], amd.identity(t)))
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
    target_file, target_agent, target_queue = next(iter(queues))
    if benchmark == "empty_kernel" and "stream_index" in (parameters or {}):
        amd.clock_module().verify_stream(directory / run["trace_dir"], parameters["stream_index"],
                                         target_agent, target_queue)
    # A process may invoke bench_run_once for more than one target. Each
    # invocation can issue its own warmer before the corresponding dispatch.
    first_start, last_start = min(starts), max(starts)
    if any((path, agent) != (target_file, target_agent) or end > last_start
           for path, agent, end in warmers):
        raise ValueError("unexpected vector-add warmer outside the target trace, GPU or time range")
    if warmers and not any(end <= first_start for _, _, end in warmers):
        raise ValueError("no vector-add warmer completed before the first target")
    if replay is not None:
        replay.extend(e[3] for e in events[-len(measured):])
    return [e[2] for e in events[-len(measured):]], bool(warmers)


def warmup_settings(*layers):
    values = set()
    for layer in layers:
        for k in ("clock_warmup", "vector_add_warmup"):
            if k not in layer:
                continue
            setting = str(layer[k]).lower()
            if setting in ("true", "vector_add"):
                values.add(True)
            elif setting in ("false", "none"):
                values.add(False)
            else:
                raise ValueError(f"unrecognized {k}: {layer[k]!r}")
    return values


def export(collection, templates):
    info = json.loads((collection / "collection.json").read_text())
    if info["schema_version"] != 1:
        raise ValueError("unsupported dispatch collection schema")
    clock = info.get("timer") == "wave-clock"
    if clock and info["repetitions"] % 2 == 0:
        raise ValueError("wave-clock needs an odd sample count")
    checked = {}
    configs = {}
    for c in json.loads((collection / "plan.json").read_text()):
        k = key(c["benchmark"], c["axis"], c["x"], c["parameters"])
        if k in configs:
            raise ValueError(f"duplicate physical configuration {k}")
        configs[k] = c
    reps = defaultdict(dict)
    with (collection / "runs.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            case = reps[r["case"]]
            if r["rep"] in case:
                raise ValueError(f"duplicate repetition {r['case']}/{r['rep']}")
            case[r["rep"]] = r

    matched, uncollected, incomplete = set(), 0, set()
    rejected = []
    output = []
    for path in templates:
        with gzip.open(path, "rt") as f:
            template = json.load(f)
        for s in template["series"]:
            cases = []
            for old in s["cases"]:
                params = {**s["parameters"], **old.get("parameters", {})}
                k = key(s["benchmark"], s["axis"], old["x"], params)
                if k not in configs:
                    uncollected += 1
                    continue
                config = configs[k]
                cid = config["case"]
                matched.add(cid)
                runs = reps.get(cid, {})
                if set(runs) != set(range(1, info["repetitions"]+1)) or any(r["status"] != "ok" for r in runs.values()):
                    incomplete.add(cid)
                    continue
                try:
                    expected = [launch[:-1] for launch in old["launches"]]
                    if not expected:
                        raise ValueError("no expected launches")
                    modes = warmup_settings(template, s, old, params, config["parameters"])
                    identities = []
                    samples = []
                    for run in runs.values():
                        replay = [] if clock else None
                        samples.append(read_dispatches(collection, run, expected, k[0], params, replay=replay))
                        if clock:
                            if identities and replay != identities:
                                raise ValueError("binary, architecture or dynamic resources changed across repetitions")
                            identities = replay
                    for launch in identities:
                        sha = launch["object_sha256"]
                        if sha not in checked:
                            checked[sha] = amd.verify_replay(amd.objects(collection), launch)
                        if checked[sha] != amd.replay_key(launch):
                            raise ValueError("symbol or architecture differs from replay image")
                    traces, observed = zip(*samples)
                    if len(modes.union(observed)) != 1:
                        raise ValueError("vector-add warmup disagrees between runs, plan or template")
                except (OSError, ValueError, KeyError, csv.Error) as exc:
                    rejected.append({"benchmark": k[0], "case": cid, "template_case": old["case"], "reason": str(exc)})
                    continue
                identity = {field: old[field] for field in ("case", "x", "args", "parameters") if field in old}
                if clock:
                    identity["replay"] = identities
                cases.append({**identity, "repetitions": len(traces), "vector_add_warmup": observed[0],
                              "launches": [[*sig, median(times)] for sig, times in zip(expected, zip(*traces))]})
            if cases:
                identity = {field: s[field] for field in ("kind", "sample", "benchmark", "axis", "parameters")}
                output.append({**identity, "cases": cases})
    print(f"{len(matched)} matched configurations, {len(incomplete)} incomplete, {len(rejected)} rejected template cases, "
          f"{len(configs)-len(matched)} hardware configurations without a template; "
          f"{uncollected} template cases outside this collection", file=sys.stderr)
    if not output:
        raise ValueError("no complete matching configurations" + (f"; first rejection: {rejected[0]}" if rejected else ""))
    return {**info, "incomplete_cases": sorted(incomplete), "rejected_cases": rejected, "series": output}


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
