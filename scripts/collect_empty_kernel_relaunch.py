#!/usr/bin/env python3
"""Collect matched MI300X kernel traces for five consecutive empty launches."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys

from collect_rocm import run_clamped, select_gpu


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "tier1/empty_kernel/hip"
DIMS = [f"{kind}_Size_{axis}" for kind in ("Grid", "Workgroup") for axis in "XYZ"]
CASE_FIELDS = ("num_blocks", "block_size", "launch_count", "sync_mode")
SAMPLE_FIELDS = (*CASE_FIELDS, "repetition", "launch", "dispatch_id", "agent_id",
                 "queue_id", "start_ns", "end_ns", "duration_ns", "gap_ns")
SUMMARY_FIELDS = ("num_blocks", "block_size", "sync_mode", "launch",
                  "median_ns", "median_gap_ns")


def dispatches(paths, case, repetition):
    """Validate a process's trace, retaining signed gaps and raw timestamps."""
    targets, warmers = [], []
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                name = row["Kernel_Name"].partition("(")[0]
                if name in ("empty_kernel", "_Z12empty_kernelv"):
                    targets.append((path, row))
                if name == "bench_warmer_kernel":
                    warmers.append((path, row))
    if len(targets) != case["launch_count"]:
        raise ValueError(f"expected {case['launch_count']} empty dispatches, got {len(targets)}")
    identities = {(path, r["Agent_Id"], r["Queue_Id"]) for path, r in targets}
    if len(identities) != 1:
        raise ValueError("empty dispatches spanned multiple trace files, GPUs or queues")
    trace, agent, queue = identities.pop()
    targets.sort(key=lambda pair: int(pair[1]["Dispatch_Id"]))
    ids = [int(r["Dispatch_Id"]) for _, r in targets]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate empty dispatch IDs")
    first_start = min(int(r["Start_Timestamp"]) for _, r in targets)
    if not any(path == trace and row["Agent_Id"] == agent and
               int(row["End_Timestamp"]) <= first_start for path, row in warmers):
        raise ValueError("no completed same-GPU vector-add warmer")
    if any(path == trace and row["Agent_Id"] == agent and
           int(row["End_Timestamp"]) > first_start for path, row in warmers):
        raise ValueError("vector-add warmer overlaps or follows the empty dispatches")

    block = case["block_size"]
    geometry = [case["num_blocks"] * block, 1, 1, block, 1, 1]
    samples, previous_end = [], None
    for launch, (_, row) in enumerate(targets, 1):
        start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
        if end <= start or [int(row[k]) for k in DIMS] != geometry:
            raise ValueError("invalid timestamp or geometry in empty dispatch")
        samples.append(dict(**case, repetition=repetition, launch=launch,
                            dispatch_id=int(row["Dispatch_Id"]), agent_id=agent,
                            queue_id=queue, start_ns=start, end_ns=end,
                            duration_ns=end - start,
                            gap_ns=None if previous_end is None else start - previous_end))
        previous_end = end
    return samples


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=BENCH / "empty_kernel")
    parser.add_argument("--reps", type=int, default=7)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    cases = json.loads((BENCH / "relaunch_cases.json").read_text())["cases"]
    index, bdf, name = select_gpu(args.gpu)
    if "MI300X" not in name.upper():
        parser.error("the relaunch calibration is defined for MI300X")
    output, binary = args.output.resolve(), args.binary.resolve(strict=True)
    output.mkdir()
    (output / "metadata.json").write_text(json.dumps({
        "gpu": name, "pci": bdf, "cases": cases, "repetitions": args.reps,
        "gfx_limits_mhz": [1680, 1680], "vector_add_warmup": True,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "rocprofv3": subprocess.check_output(["rocprofv3", "--version"], text=True).strip(),
    }, indent=2) + "\n")

    def collect(sample):
        rows = []
        # Interleave cases by repetition to reduce bias from drift.
        for repetition in range(1, args.reps + 1):
            for case in cases:
                label = "_".join(str(case[k]) for k in CASE_FIELDS)
                trace = output / f"{label}-r{repetition}"
                trace.mkdir()
                env = {**os.environ, "HIP_VISIBLE_DEVICES": str(index),
                       "BENCH_PARAM_vector_add_warmup": "true",
                       **{f"BENCH_PARAM_{k}": str(case[k]) for k in CASE_FIELDS}}
                sample()
                with (trace / "command.log").open("w") as log:
                    subprocess.run(["rocprofv3", "--kernel-trace", "--output-format", "csv",
                                    "--output-directory", str(trace), "--output-file", "trace",
                                    "--", str(binary)], env=env, check=True, timeout=120,
                                   stdout=log, stderr=subprocess.STDOUT)
                rows += dispatches(sorted(trace.glob("*kernel_trace.csv")), case, repetition)
                sample()
        return rows

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    with (output / "clocks.jsonl").open("w") as log:
        samples = run_clamped(bdf, name, 1680, log, collect)
    write_csv(output / "hardware-samples.csv", SAMPLE_FIELDS, samples)
    summary = []
    for case in cases:
        for launch in range(1, case["launch_count"] + 1):
            rows = [r for r in samples if r["launch"] == launch and
                    all(r[k] == case[k] for k in CASE_FIELDS)]
            summary.append(dict(num_blocks=case["num_blocks"], block_size=case["block_size"],
                                sync_mode=case["sync_mode"], launch=launch,
                                median_ns=median(r["duration_ns"] for r in rows),
                                median_gap_ns=median(r["gap_ns"] for r in rows) if launch > 1 else None))
    write_csv(output / "hardware.csv", SUMMARY_FIELDS, summary)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
