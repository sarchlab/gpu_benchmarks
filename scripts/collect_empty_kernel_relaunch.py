#!/usr/bin/env python3
"""Collect matched MI300X kernel traces for three consecutive empty launches."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import time
from statistics import median
import subprocess
import sys

from collect_rocm import campaign_clock_log, limits, run_clamped, select_gpu


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "tier1/empty_kernel/hip"
DIMS = [f"{kind}_Size_{axis}" for kind in ("Grid", "Workgroup") for axis in "XYZ"]
CASE_FIELDS = ("num_blocks", "block_size", "launch_count", "sync_mode")
SYMBOLS = {
    "empty_kernel": "A",
    "_Z12empty_kernelv": "A",
    "empty_kernel_b": "B",
}
SAMPLE_FIELDS = (*CASE_FIELDS, "repetition", "launch", "dispatch_id", "agent_id",
                 "queue_id", "start_ns", "end_ns", "duration_ns", "gap_ns")
SUMMARY_FIELDS = ("num_blocks", "block_size", "sync_mode", "launch",
                  "median_ns", "median_gap_ns")


LINEAGE_FIELDS = (*CASE_FIELDS, "repetition", "source", "measured_launch_count",
                  "trace_file", "trace_sha256")


def case_dir(case, repetition):
    fields = (*CASE_FIELDS, "launch_sequence") if "launch_sequence" in case else CASE_FIELDS
    return "_".join(str(case[k]) for k in fields) + f"-r{repetition}"


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dispatches(paths, case, repetition):
    """Validate a process's trace, retaining signed gaps and raw timestamps."""
    targets, warmers = [], []
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                name = row["Kernel_Name"].partition("(")[0]
                if name in SYMBOLS:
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
    sequence = case.get("launch_sequence", "A" * case["launch_count"])
    observed = "".join(SYMBOLS[r["Kernel_Name"].partition("(")[0]] for _, r in targets)
    if observed != sequence:
        raise ValueError(f"expected sequence {sequence}, got {observed}")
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
        if "launch_sequence" in case:
            samples[-1]["kernel"] = {"A": "empty_kernel", "B": "empty_kernel_b"}[observed[launch - 1]]
        previous_end = end
    return samples


def write_csv(path, fields, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def validate_donors(donors, metadata, output):
    """Qualify donor campaigns and preserve their clock logs and metadata."""
    for index, donor in enumerate(donors):
        supplied = json.loads((donor / "metadata.json").read_text())
        for key in ("gpu", "pci", "gfx_limits_mhz", "vector_add_warmup", "binary_sha256"):
            if supplied.get(key) != metadata[key]:
                raise ValueError(f"{donor}: incompatible donor {key}")
        clock_path = donor / "clocks.jsonl"
        logs = [json.loads(line) for line in clock_path.read_text().splitlines()]
        samples = [record for record in logs if record["event"] == "sample"]
        if (not samples or logs[-1]["event"] != "restored" or
            any(set(r["domains"]) != {f"GFX_{i}" for i in range(8)} or
                limits(r["domains"]) != (1680, 1680) for r in samples)):
            raise ValueError(f"{donor}: incomplete or mixed donor clock readback")
        destination = output / "donors" / str(index)
        destination.mkdir(parents=True, exist_ok=True)
        for file in ("metadata.json", "clocks.jsonl"):
            shutil.copy2(donor / file, destination / file)
        yield (donor, index, supplied)


def find_donor(donors, case, repetition):
    measured = dict(case, launch_count=5)
    old_name = case_dir(measured, repetition)
    for donor, index, metadata in donors:
        if repetition > metadata["repetitions"] or measured not in metadata["cases"]:
            continue
        original = donor / old_name
        if not original.is_dir() or original.is_symlink():
            # Prefer the donor that owns the measured data and its clock log.
            continue
        paths = sorted(original.glob("*kernel_trace.csv"))
        log = original / "command.log"
        if len(paths) != 1 or not log.is_file():
            continue
        if not any(line.startswith('{"type":"summary",') for line in log.read_text().splitlines()):
            continue
        try:
            dispatches(paths, measured, repetition)
        except (ValueError, OSError, KeyError):
            continue
        return original, index
    return None


def stored_sample(directory, output, case, repetition):
    """Validate a finalized sample before using it during resume."""
    receipt = json.loads((directory / "receipt.json").read_text())
    measured = dict(case, launch_count=receipt["measured_launch_count"])
    paths = sorted(directory.glob("*kernel_trace.csv"))
    if (len(paths) != 1 or checksum(paths[0]) != receipt["trace_sha256"] or
            paths[0].relative_to(output).as_posix() != receipt["trace_file"]):
        raise ValueError(f"{directory}: stored trace differs from its receipt")
    rows = dispatches(paths, measured, repetition)
    return [dict(row, launch_count=case["launch_count"]) for row in rows[:case["launch_count"]]], receipt


def publish(output, rows, lineage, repetitions, sequence_campaign=False):
    sample_fields, lineage_fields, summary_fields = SAMPLE_FIELDS, LINEAGE_FIELDS, SUMMARY_FIELDS
    group_fields = ("num_blocks", "block_size", "sync_mode", "launch")
    if sequence_campaign:
        sample_fields = (*sample_fields, "launch_sequence", "kernel")
        lineage_fields = (*lineage_fields, "launch_sequence")
        summary_fields = (*summary_fields, "launch_sequence", "kernel")
        group_fields = (*group_fields, "launch_sequence", "kernel")
    write_csv(output / "hardware-samples.csv", sample_fields, rows)
    write_csv(output / "lineage.csv", lineage_fields, lineage)
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        groups.setdefault(key, []).append(row)
    summary = [
        dict(zip(group_fields, key),
             median_ns=median(row["duration_ns"] for row in group),
             median_gap_ns=median(row["gap_ns"] for row in group) if key[3] > 1 else None)
        for key, group in sorted(groups.items()) if len(group) == repetitions
    ]
    write_csv(output / "hardware.csv", summary_fields, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=BENCH / "empty_kernel")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--reuse-five", type=Path, action="append", default=[],
                        help="validated previous five-launch campaign to reuse by prefix")
    parser.add_argument("--launch-sequences", action="store_true",
                        help="collect the six 1x64 AAA, ABA and BAA comparison cases")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    if args.launch_sequences and args.reuse_five:
        parser.error("the launch-sequence comparison requires fresh measurements")
    case_set = "sequence_cases" if args.launch_sequences else "cases"
    cases = json.loads((BENCH / "relaunch_cases.json").read_text())[case_set]
    index, bdf, name = select_gpu(args.gpu)
    if "MI300X" not in name.upper():
        parser.error("the relaunch calibration is defined for MI300X")
    output, binary = args.output.resolve(), args.binary.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "gpu": name, "pci": bdf, "cases": cases, "repetitions": args.reps,
        "gfx_limits_mhz": [1680, 1680], "vector_add_warmup": True,
        "binary_sha256": checksum(binary),
        "rocprofv3": subprocess.check_output(["rocprofv3", "--version"], text=True).strip(),
        "donors": [str(path.resolve()) for path in args.reuse_five],
    }

    def collect(sample):
        rows, lineage = [], []
        reused = fresh = 0
        for repetition in range(1, args.reps + 1):
            for case in cases:
                destination = output / case_dir(case, repetition)
                if (destination / "receipt.json").exists():
                    stored, receipt = stored_sample(destination, output, case, repetition)
                else:
                    if destination.exists():
                        destination.rename(destination.with_name(destination.name + f".incomplete-{time.time_ns()}"))
                    donor = find_donor(donors, case, repetition)
                    if donor:
                        original, donor_index = donor
                        shutil.copytree(original, destination)
                        source, count = "reused_five", 5
                    else:
                        destination.mkdir()
                        env = {**os.environ, "HIP_VISIBLE_DEVICES": str(index),
                               "BENCH_PARAM_vector_add_warmup": "true",
                               **{f"BENCH_PARAM_{k}": str(v) for k, v in case.items()}}
                        sample()
                        with (destination / "command.log").open("w") as log:
                            subprocess.run(
                                ["rocprofv3", "--kernel-trace", "--output-format", "csv",
                                 "--output-directory", str(destination), "--output-file", "trace",
                                 "--", str(binary)], env=env, check=True, timeout=120,
                                stdout=log, stderr=subprocess.STDOUT)
                        sample()
                        source, count = "native_three", case["launch_count"]
                    paths = sorted(destination.glob("*kernel_trace.csv"))
                    if len(paths) != 1:
                        raise ValueError(f"{destination}: expected one kernel trace")
                    dispatches(paths, dict(case, launch_count=count), repetition)
                    receipt = dict(source=source, measured_launch_count=count,
                                   trace_file=paths[0].relative_to(output).as_posix(),
                                   trace_sha256=checksum(paths[0]))
                    if donor:
                        receipt.update(donor_index=donor_index, donor_sample=original.name)
                    write_json(destination / "receipt.json", receipt)
                    stored, receipt = stored_sample(destination, output, case, repetition)
                rows.extend(stored)
                lineage.append(dict(**case, repetition=repetition,
                                    **{field: receipt[field] for field in LINEAGE_FIELDS if field in receipt}))
                reused += receipt["source"] == "reused_five"
                fresh += receipt["source"] == "native_three"
                if (reused + fresh) % 20 == 0 or reused + fresh == args.reps*len(cases):
                    progress = dict(reused=reused, fresh=fresh,
                                    complete=reused+fresh, expected=args.reps*len(cases))
                    write_json(output / "progress.json", progress)
                    print(progress, flush=True)
                    if (reused + fresh) % 100 == 0 or reused + fresh == args.reps*len(cases):
                        publish(output, rows, lineage, args.reps, args.launch_sequences)
        return rows, lineage

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    with campaign_clock_log(output, bdf, name, 1680) as log:
        path = output / "metadata.json"
        if path.exists() and json.loads(path.read_text()) != metadata:
            raise ValueError("output already contains a different campaign")
        write_json(path, metadata)
        donors = list(validate_donors([p.resolve() for p in args.reuse_five], metadata, output))
        run_clamped(bdf, name, 1680, log, collect)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
