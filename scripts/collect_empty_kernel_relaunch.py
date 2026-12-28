#!/usr/bin/env python3
"""Collect matched MI300X kernel traces for three consecutive empty launches."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import signal
import time
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common_python"))
import amd_dispatch as amd
import tempfile

from collect_rocm import configure_clock, add_warmup_argument, campaign_clock_log, limits, run_clamped, select_gpu


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "tier1/empty_kernel/hip"
DIMS = [f"{kind}_Size_{axis}" for kind in ("Grid", "Workgroup") for axis in "XYZ"]
CASE_FIELDS = ("num_blocks", "block_size", "launch_count", "sync_mode")
SEQUENCE_FIELDS = ("num_blocks", "block_size", "sync_mode", "launch_sequence", "fence_scope")
SCOPE_SETTINGS = {"agent": "1", "system": "0"}
SCOPE_HEADERS = {"agent": 0x0B02, "system": 0x1502}
SYMBOLS = {
    "empty_kernel": "A",
    "_Z12empty_kernelv": "A",
    "empty_kernel_b": "B",
}
SAMPLE_FIELDS = (*CASE_FIELDS, "repetition", "launch", "dispatch_id", "agent_id",
                 "queue_id", "start_ns", "end_ns", "duration_ns", "gap_ns", "vector_add_warmup")
SUMMARY_FIELDS = ("num_blocks", "block_size", "sync_mode", "launch",
                  "median_ns", "median_gap_ns", "vector_add_warmup")


LINEAGE_FIELDS = (*CASE_FIELDS, "repetition", "source", "measured_launch_count",
                  "trace_file", "trace_sha256")


def sequence_cases(cases, scopes):
    return [dict(num_blocks=case["num_blocks"], block_size=case["block_size"], sync_mode=case["sync_mode"],
                 launch_sequence=sequence, fence_scope=scope)
            for scope in scopes for sequence in ("ABA", "BAA", "AAA") for case in cases]


def stream_cases(cases, gpu, timer):
    if "MI300X" in gpu.upper() and timer == "wave-clock":
        return [dict(case, stream_index=index) for case in cases for index in (2, 4)]
    return cases


def launch_count(case):
    if "launch_sequence" in case:
        return len(case["launch_sequence"])
    return case["launch_count"]


def case_dir(case, repetition):
    fields = SEQUENCE_FIELDS if "launch_sequence" in case else CASE_FIELDS
    suffix = f"_s{case['stream_index']}" if "stream_index" in case else ""
    return "_".join(str(case[k]) for k in fields) + suffix + f"-r{repetition}"


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dispatches(paths, case, repetition, warmup=False):
    """Validate a process's trace, retaining signed gaps and raw timestamps."""
    targets, warmers = [], []
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                name = row["Kernel_Name"].partition("(")[0]
                if name in SYMBOLS:
                    targets.append((path, row))
                elif name == "bench_warmer_kernel":
                    warmers.append((path, row))
                elif "stream_index" in case:
                    raise ValueError(f"unexpected dispatch in fixed-stream run: {name}")
    count = launch_count(case)
    if len(targets) != count:
        raise ValueError(f"expected {count} empty dispatches, got {len(targets)}")
    identities = {(path, r["Agent_Id"], r["Queue_Id"]) for path, r in targets}
    if len(identities) != 1:
        raise ValueError("empty dispatches spanned multiple trace files, GPUs or queues")
    trace, agent, queue = identities.pop()
    if "stream_index" in case:
        amd.clock_module().verify_stream(trace.parent, case["stream_index"], agent, queue)
    targets.sort(key=lambda pair: int(pair[1]["Dispatch_Id"]))
    sequence = case.get("launch_sequence", "A" * count)
    observed = "".join(SYMBOLS[r["Kernel_Name"].partition("(")[0]] for _, r in targets)
    if observed != sequence:
        raise ValueError(f"expected sequence {sequence}, got {observed}")
    ids = [int(r["Dispatch_Id"]) for _, r in targets]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate empty dispatch IDs")
    first_start = min(amd.order(r)[0] for _, r in targets)
    if not warmup and warmers:
        raise ValueError("unexpected vector-add warmer")
    if warmup and not any(path == trace and row["Agent_Id"] == agent and
                          amd.order(row)[1] <= first_start for path, row in warmers):
        raise ValueError("no completed same-GPU vector-add warmer")
    if any(path == trace and row["Agent_Id"] == agent and
           amd.order(row)[1] > first_start for path, row in warmers):
        raise ValueError("vector-add warmer overlaps or follows the empty dispatches")

    block = case["block_size"]
    geometry = [case["num_blocks"] * block, 1, 1, block, 1, 1]
    samples, previous_end = [], None
    for launch, (_, row) in enumerate(targets, 1):
        start, end = amd.order(row)
        if end <= start or [int(row[k]) for k in DIMS] != geometry:
            raise ValueError("invalid timestamp or geometry in empty dispatch")
        samples.append(dict(**case, repetition=repetition, launch=launch, vector_add_warmup=warmup,
                            dispatch_id=int(row["Dispatch_Id"]), agent_id=agent,
                            queue_id=queue, **amd.timing(row, True),
                            gap_ns=None if previous_end is None or "Duration_ns" in row else start - previous_end))
        if "launch_sequence" in case:
            samples[-1]["kernel"] = {"A": "empty_kernel", "B": "empty_kernel_b"}[observed[launch - 1]]
        previous_end = end
    return samples


def write_csv(path, fields, rows):
    if rows and "object_sha256" in rows[0]:
        fields = tuple(k for k in fields if k not in ("start_ns", "end_ns", "gap_ns", "median_gap_ns")) + amd.IDENTITY
        rows = [{k: v for k, v in r.items() if k in fields} for r in rows]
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
        supplied.setdefault("timer", "rocprofv3")
        for key in ("timer", "gpu", "pci", "gfx_limits_mhz", "vector_add_warmup", "binary_sha256"):
            if supplied.get(key) != metadata[key]:
                raise ValueError(f"{donor}: incompatible donor {key}")
        clock_path = donor / "clocks.jsonl"
        logs = [json.loads(line) for line in clock_path.read_text().splitlines()]
        samples = [record for record in logs if record["event"] == "sample"]
        if (not samples or logs[-1]["event"] != "restored" or
            any(set(r["domains"]) != {f"GFX_{i}" for i in range(8)} or
                limits(r["domains"]) != tuple(metadata["gfx_limits_mhz"]) for r in samples)):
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
            dispatches(paths, measured, repetition, metadata["vector_add_warmup"])
        except (ValueError, OSError, KeyError):
            continue
        return original, index
    return None


def stored_sample(directory, output, case, repetition, warmup=False):
    """Validate a finalized sample before using it during resume."""
    receipt = json.loads((directory / "receipt.json").read_text())
    measured = case if "launch_sequence" in case else dict(case, launch_count=receipt["measured_launch_count"])
    if "launch_sequence" in case and receipt["measured_launch_count"] != launch_count(case):
        raise ValueError(f"{directory}: stored sequence has a different launch count")
    if "stream_index" in case and (
            receipt["measured_launch_count"] != launch_count(case) or receipt["source"] != "native_three" or
            checksum(directory / "queue_order.csv") != receipt["queue_order_sha256"]):
        raise ValueError(f"{directory}: inconsistent fixed-stream receipt")
    paths = sorted(directory.glob("*kernel_trace.csv"))
    if (len(paths) != 1 or checksum(paths[0]) != receipt["trace_sha256"] or
            paths[0].relative_to(output).as_posix() != receipt["trace_file"]):
        raise ValueError(f"{directory}: stored trace differs from its receipt")
    rows = dispatches(paths, measured, repetition, warmup)
    if "launch_sequence" in case:
        return rows, receipt
    return [dict(row, launch_count=case["launch_count"]) for row in rows[:case["launch_count"]]], receipt


def publish(output, rows, lineage, repetitions, sequence_campaign=False):
    sample_fields, lineage_fields, summary_fields = SAMPLE_FIELDS, LINEAGE_FIELDS, SUMMARY_FIELDS
    group_fields = ("num_blocks", "block_size", "sync_mode", "launch", "vector_add_warmup")
    if sequence_campaign:
        sample_fields = tuple(field for field in sample_fields if field != "launch_count")
        sample_fields += ("launch_sequence", "fence_scope", "kernel")
        lineage_fields = tuple(field for field in lineage_fields if field != "launch_count")
        lineage_fields += ("launch_sequence", "fence_scope")
        summary_fields += ("launch_sequence", "fence_scope", "kernel")
        group_fields += ("launch_sequence", "fence_scope", "kernel")
    if rows and "stream_index" in rows[0]:
        sample_fields += ("stream_index",)
        group_fields += ("stream_index",)
        summary_fields += ("stream_index",)
        lineage_fields += ("stream_index", "queue_order_sha256")
    write_csv(output / "hardware-samples.csv", sample_fields, rows)
    write_csv(output / "lineage.csv", lineage_fields, lineage)
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        groups.setdefault(key, []).append(row)
    summary = [
        dict(zip(group_fields, key),
             **amd.identity(group[0]), median_ns=amd.checked_median(group, repetitions),
             median_gap_ns=median(row["gap_ns"] for row in group) if key[3] > 1 and group[0]["gap_ns"] is not None else None)
        for key, group in sorted(groups.items()) if len(group) == repetitions
    ]
    write_csv(output / "hardware.csv", summary_fields, summary)


def case_env(index, case, warmup=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("BENCH_PARAM_")}
    env.update(HIP_VISIBLE_DEVICES=str(index), BENCH_PARAM_vector_add_warmup=str(warmup).lower(),
               **{f"BENCH_PARAM_{k}": str(v) for k, v in case.items() if k != "fence_scope"})
    if "stream_index" in case:
        env["GPU_MAX_HW_QUEUES"] = "8"
        env.pop("AMD_OPT_FLUSH", None)
    if "launch_sequence" in case:
        # Also runs the earlier A/B executable, which requires this fixed value.
        env["BENCH_PARAM_launch_count"] = str(launch_count(case))
        env.pop("AMD_LOG_LEVEL", None)
        scope = case.get("fence_scope")
        if scope is None:
            env.pop("AMD_OPT_FLUSH", None)
        else:
            env["AMD_OPT_FLUSH"] = SCOPE_SETTINGS[scope]
    return env


def verify_headers(text, expected):
    # Initialization and the warmer can issue their own dispatches.
    headers = [int(h, 16) for h in re.findall(r"Dispatch Header = 0x([0-9a-fA-F]+)", text)]
    tail = headers[-3:]
    if tail != [expected] * 3:
        raise ValueError(f"unexpected HIP target dispatch headers {tail}; expected {expected:#06x}")
    return tail


def verify_scopes(binary, index, output, gpu, sample, warmup):
    """Run separate runtime-log diagnostics outside the timing collection."""
    evidence = output / "fence-packet-check"
    evidence.mkdir(exist_ok=True)
    verified = []
    combinations = itertools.product((*SCOPE_SETTINGS, None), ("each", "end"), ("AAA", "ABA", "BAA"))
    for scope, mode, sequence in combinations:
        grid = dict(num_blocks=1, block_size=64, sync_mode=mode, launch_sequence=sequence)
        for case in stream_cases([grid], gpu, amd.timer()):
            variant = {"stream_index": case["stream_index"]} if "stream_index" in case else {}
            if scope:
                case["fence_scope"] = scope
            env = {**case_env(index, case, warmup), "AMD_LOG_LEVEL": "5", "AMD_LOG_ASYNC": "0"}
            env.pop("AMD_LOG_LEVEL_FILE", None)
            label = f"{scope or 'default'}-{mode}-{sequence}"
            if variant:
                label += f"-s{case['stream_index']}"
            log = evidence / f"{label}.log"
            diagnostic_trace = Path(tempfile.mkdtemp(prefix=f"{label}-", dir=evidence))
            sample()
            with log.open("w") as stream:
                subprocess.run(
                    [amd.profiler(), "--kernel-trace", "--output-format", "csv",
                     "--output-directory", str(diagnostic_trace), "--output-file", "trace",
                     "--", str(binary)], env=env, check=True, timeout=120,
                    stdout=stream, stderr=subprocess.STDOUT)
            scope_case = dict(case, fence_scope=scope or "agent")
            dispatches(sorted(diagnostic_trace.glob("*kernel_trace.csv")), scope_case, 1, warmup)
            sample()
            headers = verify_headers(log.read_text(), SCOPE_HEADERS[scope or "agent"])
            verified.append(dict(scope=scope or "default", sync_mode=mode, launch_sequence=sequence,
                                 headers=headers, log=log.name, sha256=checksum(log), **variant))
    write_json(evidence / "verified.json", dict(binary_sha256=checksum(binary), vector_add_warmup=warmup, checks=verified))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_warmup_argument(parser)
    parser.add_argument("--clock-mhz", type=int, default=1680)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=BENCH / "empty_kernel")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--reuse-five", type=Path, action="append", default=[],
                        help="reuse the prefix of a historical rocprofv3 five-launch campaign")
    parser.add_argument("--launch-sequences", action="store_true",
                        help="collect AAA, ABA and BAA across the full relaunch grid")
    parser.add_argument("--fence-scope", choices=("agent", "system", "both"), default="both",
                        help="HIP acquire/release scope for the launch-sequence sweep")
    parser.add_argument("--scope-check-only", action="store_true",
                        help="verify HIP packet scopes without recording timed dispatches")
    args = parser.parse_args()
    warmup = args.vector_add_warmup == "true"
    if args.reps < 1 or (amd.timer() == "wave-clock" and args.reps % 2 == 0):
        parser.error("--reps must be positive and odd with wave-clock")
    if args.reuse_five and amd.timer() != "rocprofv3":
        parser.error("--reuse-five requires GPUBENCH_TIMER=rocprofv3")
    if args.scope_check_only and not args.launch_sequences:
        parser.error("--scope-check-only requires --launch-sequences")
    if args.launch_sequences and args.reuse_five:
        parser.error("the launch-sequence comparison requires fresh measurements")
    cases = json.loads((BENCH / "relaunch_cases.json").read_text())["cases"]
    scopes = tuple(SCOPE_SETTINGS) if args.fence_scope == "both" else (args.fence_scope,)
    if args.launch_sequences:
        cases = sequence_cases(cases, scopes)
    index, bdf, name = select_gpu(args.gpu)
    if not any(m in name.upper() for m in ("MI300X", "MI355X")):
        parser.error("the relaunch calibration is defined for MI300X or MI355X")
    cases = stream_cases(cases, name, amd.timer())
    if warmup and "stream_index" in cases[0]:
        parser.error("MI300X empty_kernel stream calibration requires --vector-add-warmup false")
    output, binary = args.output.resolve(), args.binary.resolve(strict=True)
    configure_clock(output, name)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "timer": amd.timer(),
        "gpu": name, "pci": bdf, "cases": cases, "repetitions": args.reps,
        "gfx_limits_mhz": [args.clock_mhz, args.clock_mhz], "vector_add_warmup": warmup,
        "binary_sha256": checksum(binary),
        "rocprofv3": subprocess.check_output([amd.profiler(), "--version"], text=True).strip(),
        "donors": [str(path.resolve()) for path in args.reuse_five],
    }

    def collect(sample):
        if args.launch_sequences:
            verify_scopes(binary, index, output, name, sample, warmup)
        if args.scope_check_only:
            return
        rows, lineage = [], []
        checked = {}
        reused = fresh = 0
        for repetition in range(1, args.reps + 1):
            for case in cases:
                destination = output / case_dir(case, repetition)
                if (destination / "receipt.json").exists():
                    stored, receipt = stored_sample(destination, output, case, repetition, warmup)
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
                        env = case_env(index, case, warmup)
                        sample()
                        with (destination / "command.log").open("w") as log:
                            subprocess.run(
                                [amd.profiler(), "--kernel-trace", "--output-format", "csv",
                                 "--output-directory", str(destination), "--output-file", "trace",
                                 "--", str(binary)], env=env, check=True, timeout=120,
                                stdout=log, stderr=subprocess.STDOUT)
                        sample()
                        source, count = "native_three", launch_count(case)
                    paths = sorted(destination.glob("*kernel_trace.csv"))
                    if len(paths) != 1:
                        raise ValueError(f"{destination}: expected one kernel trace")
                    measured = case if "launch_sequence" in case else dict(case, launch_count=count)
                    dispatches(paths, measured, repetition, warmup)
                    receipt = dict(source=source, measured_launch_count=count,
                                   trace_file=paths[0].relative_to(output).as_posix(),
                                   trace_sha256=checksum(paths[0]))
                    if "stream_index" in case:
                        receipt["queue_order_sha256"] = checksum(destination / "queue_order.csv")
                    if donor:
                        receipt.update(donor_index=donor_index, donor_sample=original.name)
                    write_json(destination / "receipt.json", receipt)
                    stored, receipt = stored_sample(destination, output, case, repetition, warmup)
                amd.check_records(stored, checked, output)
                rows.extend(stored)
                lineage.append(dict(**case, repetition=repetition,
                                    **{field: receipt[field] for field in (*LINEAGE_FIELDS, "queue_order_sha256") if field in receipt}))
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
    with campaign_clock_log(output, bdf, name, args.clock_mhz) as log:
        path = output / "metadata.json"
        if path.exists() and json.loads(path.read_text()) != metadata:
            raise ValueError("output already contains a different campaign")
        write_json(path, metadata)
        donors = list(validate_donors([p.resolve() for p in args.reuse_five], metadata, output))
        run_clamped(bdf, name, args.clock_mhz, log, collect)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
