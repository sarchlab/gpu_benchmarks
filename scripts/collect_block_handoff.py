#!/usr/bin/env python3
"""Collect one-wave-per-block handoffs separately from the historical line sweep."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common_python"))
import amd_dispatch as amd
import signal
import subprocess
import tempfile
import time

from collect_rocm import configure_clock, add_warmup_argument, campaign_clock_log, run_clamped, select_gpu

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "tier1/xcd_line_handoff/hip"
SIZES_MIB = (2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384)
DIMS = [f"{kind}_Size_{axis}" for kind in ("Grid", "Workgroup") for axis in "XYZ"]
ROLES = ("producer", "consumer")


def cases():
    for producer in ("write", "read_write"):
        for consumer in ("read", "write", "read_write"):
            for target in ("same", "other"):
                for rotation in ((0, 1, 2, 4, 8) if target == "same" else (0,)):
                    for width in (4096, 8192):
                        for size in SIZES_MIB:
                            yield dict(pattern="block_handoff", producer_op=producer, consumer_op=consumer,
                                       consumer_buffer=target, rotation=rotation, bytes_per_wave=width,
                                       payload_kib=size * 1024)


def symbols(case, diagnostic=False):
    return ["xcd_block_" + role + "_" + case[role + "_op"] + ("_diag" if diagnostic else "")
            for role in ROLES]


def dispatches(trace, case, rep, raw, warmup=False):
    blocks = case["payload_kib"] * 1024 // case["bytes_per_wave"]
    rows = sorted(csv.DictReader(trace.splitlines()), key=lambda row: int(row["Dispatch_Id"]))
    targets = [r for r in rows if r["Kernel_Name"].startswith("xcd_block_")]
    if [r["Kernel_Name"].partition("(")[0] for r in targets] != symbols(case):
        raise ValueError(f"{raw}: unexpected target symbols")
    if len({(r["Queue_Id"], r["Agent_Id"]) for r in targets}) != 1:
        raise ValueError(f"{raw}: expected one agent and queue")
    first, second = targets
    if int(first["Dispatch_Id"]) >= int(second["Dispatch_Id"]) or (
            amd.order(first)[1] > amd.order(second)[0]):
        raise ValueError(f"{raw}: invalid dispatch order")
    warm = [r for r in rows if r["Kernel_Name"].partition("(")[0] == "bench_warmer_kernel"]
    if bool(warm) != warmup or any(r["Agent_Id"] != first["Agent_Id"] or
                                  amd.order(r)[1] > amd.order(first)[0] for r in warm):
        raise ValueError(f"{raw}: unexpected, missing or late vector-add warmer")
    result = []
    for role, row in zip(ROLES, targets):
        start, end = amd.order(row)
        if not start < end or (isinstance(start, int) and start <= 0) or [int(row[k]) for k in DIMS] != [blocks * 64, 1, 1, 64, 1, 1]:
            raise ValueError(f"{raw}: invalid timestamps or geometry")
        result.append(dict(case, vector_add_warmup=warmup, repetition=rep, kernel=role, **({} if "Duration_ns" in row else {"kernel_symbol": row["Kernel_Name"].partition("(")[0]}),
                           num_blocks=blocks, threads_per_block=64, queue_id=row["Queue_Id"], agent_id=row["Agent_Id"],
                           dispatch_id=row["Dispatch_Id"], **amd.timing(row, True),
                           raw_dir=raw))
    return result


def validate(log, case, diagnostic):
    records = [json.loads(line) for line in log.splitlines() if line.startswith('{"type":')]
    kernels = [r for r in records if r["type"] == "kernel"]
    if [r["name"] for r in kernels] != symbols(case, diagnostic):
        raise ValueError("unexpected benchmark records")
    for kernel in kernels:
        params = kernel["params"]
        if params["verification"] != "full_cpu_v1" or any(params[k] != v for k, v in case.items()):
            raise ValueError("verification or parameters differ")
    if not diagnostic:
        return
    blocks = case["payload_kib"] * 1024 // case["bytes_per_wave"]
    count = cross = 0
    for line in log.splitlines():
        if line.startswith("chunk,"):
            chunk, src, w, dst = map(int, line.split(",")[1:])
            if not (chunk == count and 0 <= src < 8 and 0 <= dst < 8 and
                    w == (chunk - case["rotation"]) % blocks):
                raise ValueError("invalid joined XCD records")
            count += 1
            cross += src != dst
    if count != blocks:
        raise ValueError("incomplete placement")
    return [dict(case, chunks=blocks, same_xcd=blocks-cross, cross_xcd=cross,
                 handoff_fraction=cross / blocks if case["consumer_buffer"] == "same" else "")]


def run_binary(tmp, env, diagnostic):
    binary = str(BENCH / "xcd_line_handoff")
    if diagnostic:
        return subprocess.check_output([binary], text=True, env=env)
    # Capture only the application protocol. Profiler chatter is independent.
    stdout = Path(tmp) / "benchmark.jsonl"
    subprocess.run([amd.profiler(), "--kernel-trace", "--output-format", "csv",
                    "--output-directory", tmp, "--output-file", "trace", "--",
                    "sh", "-c", 'exec "$1" >"$2"', "handoff", binary, str(stdout)],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    return stdout.read_text()


def collect_one(index, case, rep, gpu, output, diagnostic, warmup):
    raw = f"{index:04d}-r{rep}.json.gz"
    path = output / raw
    if path.exists():
        with gzip.open(path, "rt") as source:
            record = json.load(source)
    else:
        env = {k: v for k, v in os.environ.items() if not k.startswith("BENCH_PARAM_")}
        env.update({"BENCH_PARAM_" + k: str(v) for k, v in case.items()})
        env.update(HIP_VISIBLE_DEVICES=str(gpu), BENCH_PARAM_verify="true",
                   BENCH_PARAM_vector_add_warmup=str(warmup).lower(), XCD_HANDOFF_DIAGNOSTIC=str(int(diagnostic)))
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            record = dict(log=run_binary(tmp, env, diagnostic), vector_add_warmup=warmup)
            if not diagnostic:
                trace, = Path(tmp).rglob("*kernel_trace.csv")
                record["trace"] = trace.read_text()
    if record.get("vector_add_warmup") is not warmup:
        raise ValueError(f"{raw}: different or unknown vector-add warmup mode")
    result = validate(record["log"], case, diagnostic)
    if diagnostic:
        for row in result:
            row["vector_add_warmup"] = warmup
    else:
        result = dispatches(record["trace"], case, rep, raw, warmup)
    if not path.exists():
        temp = path.with_suffix(".tmp")
        with gzip.open(temp, "wt") as dest:
            json.dump(record, dest)
        temp.replace(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_warmup_argument(parser)
    parser.add_argument("--clock-mhz", type=int, default=1680)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    warmup = args.vector_add_warmup == "true"
    matrix = list(cases())
    if args.stop is None:
        args.stop = len(matrix)
    if not 0 <= args.start < args.stop <= len(matrix):
        parser.error("expected a nonempty zero-based half-open case range")
    if args.plan:
        for i in range(args.start, args.stop):
            print(json.dumps(dict(matrix[i], index=i)))
        return
    if not args.output:
        parser.error("--output is required for collection")
    gpu, bdf, name = select_gpu(args.gpu)
    if not any(m in name.upper() for m in ("MI300X", "MI355X")):
        parser.error("expected MI300X or MI355X")
    output = args.output.resolve()
    configure_clock(output, name)
    output.mkdir(parents=True, exist_ok=True)
    obj = "xcd_block_handoff_diag.hsaco" if args.diagnostic else "xcd_block_handoff.hsaco"
    metadata = dict(timer=amd.timer(), vector_add_warmup=warmup, diagnostic=args.diagnostic, gpu=name, pci=bdf, clock_mhz=args.clock_mhz,
                    object_sha256=hashlib.sha256((BENCH / obj).read_bytes()).hexdigest(),
                    binary_sha256=hashlib.sha256((BENCH / "xcd_line_handoff").read_bytes()).hexdigest())

    if not args.diagnostic:
        metadata["profiler"] = subprocess.check_output([amd.profiler(), "--version"], text=True).strip()

    def collect(sample):
        last = time.monotonic()
        csv_name = "placement" if args.diagnostic else "dispatches"
        if args.start or args.stop != len(matrix):
            csv_name += f"-{args.start}-{args.stop}"
        target = output / (csv_name + ".csv")
        temp = target.with_suffix(".tmp")
        writer = None
        samples = []
        checked = {}
        with temp.open("w", newline="") as dest:
            for i in range(args.start, args.stop):
                for rep in range(1, 2 if args.diagnostic else 6):
                    rows = collect_one(i, matrix[i], rep, gpu, output, args.diagnostic, warmup)
                    if not args.diagnostic:
                        amd.check_records(rows, checked, output)
                    if writer is None:
                        writer = csv.DictWriter(dest, list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)
                    if not args.diagnostic and amd.timer() == "wave-clock":
                        if any("object_sha256" not in r for r in rows):
                            raise ValueError("legacy trace in hardware-clock campaign")
                        samples.extend(dict(r, case=i, launch=j) for j, r in enumerate(rows, 1))
                    if time.monotonic() - last >= 5:
                        sample()
                        last = time.monotonic()
                dest.flush()
                print(f"{i+1}/{args.stop}", flush=True)
        sample()
        if samples:
            with (output / (csv_name + "-medians.jsonl")).open("w") as out:
                for event in amd.medians(samples, ("case", "launch"), 5):
                    print(json.dumps(event), file=out)
        temp.replace(target)

    def interrupt(signum, frame):
        # Repeated terminal signals must not interrupt clock restoration.
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, interrupt)
    with campaign_clock_log(output, bdf, name, args.clock_mhz) as log:
        path = output / "metadata.json"
        if path.exists() and json.loads(path.read_text()) != metadata:
            raise ValueError("resume requires the original binary, object, profiler and mode")
        path.write_text(json.dumps(metadata, indent=2) + "\n")
        run_clamped(bdf, name, args.clock_mhz, log, collect)


if __name__ == "__main__":
    main()
