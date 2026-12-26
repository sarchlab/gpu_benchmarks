#!/usr/bin/env python3
"""Collect MI300X empty AQL dispatches with controlled release fences."""
import argparse
import itertools
import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common_python"))
import amd_dispatch as amd

from collect_empty_kernel_relaunch import BENCH, SAMPLE_FIELDS, checksum, dispatches, write_csv, write_json
from collect_rocm import configure_clock, add_warmup_argument, campaign_clock_log, run_clamped, select_gpu

SCOPES = {"none": 0, "agent": 1, "system": 2}
RELEASE_SHIFT = 11
COMMON_HEADER = 2 | (1 << 8) | (2 << 9)
RELEASE_MASK = 3 << RELEASE_SHIFT
SCOPE_FIELDS = (*SAMPLE_FIELDS, "release_fence", "queue_index", "header", "setup")


def packets(log, scope, count):
    records = []
    for line in log.read_text().splitlines():
        if not line.startswith('{"type":"aql_packet",'):
            continue
        record = json.loads(line)
        header = record["header"]
        if (header & ~RELEASE_MASK != COMMON_HEADER or
                (header & RELEASE_MASK) >> RELEASE_SHIFT != SCOPES[scope] or
                record["setup"] != 1 or record["release_fence"] != scope):
            raise ValueError("unexpected release/acquire scope or other AQL packet field")
        records.append(record)
    if ([r["launch"] for r in records] != list(range(1, count+1)) or
            len({r["queue_index"] for r in records}) != count or
            any(b["queue_index"] != a["queue_index"] + 1 for a, b in zip(records, records[1:]))):
        raise ValueError("incomplete or unordered AQL packet readbacks")
    return records


def read_sample(path, case, rep, warmup=False):
    trace_paths = sorted(path.glob("*kernel_trace.csv"))
    rows = dispatches(trace_paths, case, rep, warmup)
    return [dict(row, **{key: packet[key] for key in ("queue_index", "header", "setup")})
            for row, packet in zip(rows, packets(path / "command.log", case["release_fence"], case["launch_count"]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_warmup_argument(parser)
    parser.add_argument("--clock-mhz", type=int, default=1680)
    parser.add_argument("--gpu", type=int, choices=[0],
                        help="the host must expose exactly one GPU (index 0)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=BENCH / "empty_kernel")
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    warmup = args.vector_add_warmup == "true"
    if args.reps < 1 or (amd.timer() == "wave-clock" and args.reps % 2 == 0):
        parser.error("--reps must be positive and odd with wave-clock")
    cases = [dict(num_blocks=1, block_size=128, launch_count=3, sync_mode=mode, release_fence=scope)
             for mode, scope in itertools.product(("each", "end"), SCOPES)]
    try:
        index, bdf, name = select_gpu(None)
    except ValueError as exc:
        parser.error(f"the direct AQL sweep requires one visible GPU: {exc}")
    if not any(m in name.upper() for m in ("MI300X", "MI355X")):
        parser.error("the raw AQL fence sweep is defined for MI300X or MI355X")
    output = args.output.resolve()
    configure_clock(output, name)
    binary = args.binary.resolve(strict=True)
    object_file = binary.with_name("empty_kernel_aql.hsaco")
    output.mkdir(exist_ok=True)
    metadata = {
        "timer": amd.timer(),
        "gpu": name, "pci": bdf, "cases": cases, "repetitions": args.reps,
        "gfx_limits_mhz": [args.clock_mhz, args.clock_mhz], "vector_add_warmup": warmup,
        "acquire_fence": "system", "packet_barrier": True,
        "binary_sha256": checksum(binary), "code_object_sha256": checksum(object_file),
        "rocprofv3": subprocess.check_output([amd.profiler(), "--version"], text=True).strip(),
    }

    def collect(sample):
        rows = []
        for rep in range(1, args.reps+1):
            for case in cases:
                path = output / f"{case['sync_mode']}_{case['release_fence']}-r{rep}"
                path.mkdir(exist_ok=True)
                receipt = path / "verified.json"
                if receipt.exists():
                    old = json.loads(receipt.read_text())
                    if (checksum(path / old["trace_file"]) != old["trace_sha256"] or
                            checksum(path / "command.log") != old["log_sha256"]):
                        raise ValueError(f"{path}: stored evidence checksum differs")
                    rows.extend(read_sample(path, case, rep, warmup))
                    continue
                if any(path.iterdir()):
                    raise ValueError(f"{path}: inspect and move the incomplete capture before resuming")
                env = {**os.environ, "HIP_VISIBLE_DEVICES": str(index),
                       "BENCH_PARAM_vector_add_warmup": args.vector_add_warmup,
                       **{f"BENCH_PARAM_{key}": str(value) for key, value in case.items()}}
                sample()
                with (path / "command.log").open("w") as log:
                    subprocess.run(
                        [amd.profiler(), "--kernel-trace", "--output-format", "csv",
                         "--output-directory", str(path), "--output-file", "trace",
                         "--", str(binary)], env=env, check=True, timeout=120,
                        stdout=log, stderr=subprocess.STDOUT)
                sample()
                rows.extend(read_sample(path, case, rep, warmup))
                (trace,) = path.glob("*kernel_trace.csv")
                write_json(receipt, {"trace_file": trace.name, "trace_sha256": checksum(trace),
                                     "log_sha256": checksum(path / "command.log")})
            print(f"repetition {rep}/{args.reps} complete", flush=True)
        return rows

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    with campaign_clock_log(output, bdf, name, args.clock_mhz) as clock_log:
        path = output / "metadata.json"
        if path.exists() and json.loads(path.read_text()) != metadata:
            raise ValueError("output already contains a different campaign")
        write_json(path, metadata)
        rows = run_clamped(bdf, name, args.clock_mhz, clock_log, collect)
        amd.check_records(rows, {}, output)
        write_csv(output / "hardware-samples.csv", SCOPE_FIELDS, rows)
        summary = []
        for case in cases:
            mode, scope = case["sync_mode"], case["release_fence"]
            for ordinal in range(1, case["launch_count"]+1):
                group = [r for r in rows if (r["sync_mode"], r["release_fence"], r["launch"]) ==
                         (mode, scope, ordinal)]
                summary.append(dict(sync_mode=mode, release_fence=scope, launch=ordinal, vector_add_warmup=warmup,
                                    **amd.identity(group[0]), median_ns=amd.checked_median(group, args.reps),
                                    median_gap_ns=median(r["gap_ns"] for r in group) if ordinal>1 and group[0]["gap_ns"] is not None else None))
        write_csv(output / "hardware.csv",
                  ("sync_mode", "release_fence", "launch", "median_ns", "median_gap_ns", "vector_add_warmup"), summary)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
