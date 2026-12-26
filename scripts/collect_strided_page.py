#!/usr/bin/env python3
"""Measure the disjoint page and tile sweeps of the existing strided read/write benchmarks."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common_python"))
import amd_dispatch as amd
import signal
import subprocess
import time
import uuid

from collect_rocm import configure_clock, add_warmup_argument, ROOT, campaign_clock_log, run_clamped, select_gpu


KIB = 1024
PAGE = 2 << 20
KERNELS = {"strided_read": "strided_access", "strided_write": "strided_store"}
DIMS = [f"{kind}_Size_{axis}" for kind in ("Grid", "Workgroup") for axis in "XYZ"]


def geometries(benchmark):
    """Yield (waves per group, byte stride, policy, groups)."""
    for waves, scale in ((4, 1), (2, 2)):
        for stride in range(192, 385, 8):
            yield waves, scale * stride * KIB, "T", 1
    for waves in (2, 4, 8, 16):
        for policy in ("T", "NT"):
            yield waves, 2 * PAGE // waves, policy, 1
    for stride in (508 * KIB, 512 * KIB, 512 * KIB + 128, 516 * KIB, 520 * KIB):
        yield 4, stride, "T", 1
    if benchmark == "strided_read":
        for groups in (8, 16, 32, 64, 128, 304):
            yield 4, 512 * KIB, "T", groups


def plan():
    for benchmark in KERNELS:
        for waves, stride, policy, groups in geometries(benchmark):
            pitch = (63 * stride + 4 + 127) // 128 * 128
            pages = {(w * pitch + lane * stride) // PAGE
                     for w in range(waves) for lane in range(64)}
            for rounds in (64, 512):
                yield dict(benchmark=benchmark, sweep="page", wave_layout="private",
                           lane_stride_bytes=stride, num_waves=waves, num_blocks=groups,
                           cache_policy=policy, rounds=rounds, pages_2mib=len(pages))


def tile_plan():
    """Each row is contiguous. Permutation controls keep the address set fixed."""
    for benchmark in KERNELS:
        for width in (2, 4, 8, 16):
            for stride in (256, 384, 448, 512, 576, 1024):
                for waves in (1, 4, 16):
                    for layout in (("shared",) if waves == 1 else ("shared", "private")):
                        control = (width == 8 and stride in (448, 512)
                                   and waves in (1, 16) and layout == "shared")
                        for order in (("linear", "interleave") if control else ("linear",)):
                            for rounds in (1, 8, 64, 512):
                                yield dict(benchmark=benchmark, sweep="tile", num_waves=waves,
                                           wave_layout=layout, tile_width=width, row_stride_bytes=stride,
                                           lane_order=order, cache_policy="T", num_blocks=1, rounds=rounds)


def params(case):
    settings = {k: v for k, v in case.items() if k not in ("benchmark", "rounds", "pages_2mib")}
    axis = "reads_per_lane" if case["benchmark"] == "strided_read" else "writes_per_lane"
    settings[axis] = case["rounds"]
    return settings


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sample(folder, case, warmup=False):
    name = KERNELS[case["benchmark"]]
    with (folder / "command.log").open() as f:
        records = [json.loads(line) for line in f if line.startswith('{"type":"kernel"')]
    if len(records) != 1 or records[0]["name"] != name:
        raise ValueError(f"{folder}: unexpected benchmark output")
    observed = records[0]["params"]
    if (observed.get("verification") != "full_cpu_v1" or
            observed.get("vector_add_warmup", warmup) is not warmup or
            any(observed.get(k) != v for k, v in params(case).items())):
        raise ValueError(f"{folder}: wrong parameters or missing verification")
    trace, = folder.glob("*kernel_trace.csv")
    with trace.open(newline="") as f:
        rows = list(csv.DictReader(f))
    target, = (r for r in rows if r["Kernel_Name"].partition("(")[0] == name)
    start, end = amd.order(target)
    threads = case["num_waves"] * 64
    geometry = [threads * case["num_blocks"], 1, 1, threads, 1, 1]
    if end <= start or [int(target[k]) for k in DIMS] != geometry:
        raise ValueError(f"{folder}: invalid target timing or geometry")
    warm = [r for r in rows if r["Kernel_Name"].partition("(")[0] == "bench_warmer_kernel"]
    if bool(warm) != warmup or any(r["Agent_Id"] != target["Agent_Id"] or
                                  amd.order(r)[1] > start for r in warm):
        raise ValueError(f"{folder}: unexpected, missing or late vector-add warmer")
    return dict(**case, vector_add_warmup=warmup, kernel=name, grid_x=geometry[0], block_x=threads,
                **amd.timing(target), trace_sha256=digest(trace))


def executable(benchmark):
    return ROOT / "tier1" / benchmark / "hip" / benchmark


def collect(case, index, dest, warmup):
    env = {k: v for k, v in os.environ.items() if not k.startswith("BENCH_PARAM_")}
    env.update(HIP_VISIBLE_DEVICES=str(index), BENCH_PARAM_vector_add_warmup=str(warmup).lower(),
               BENCH_PARAM_verify="true")
    env.update({f"BENCH_PARAM_{k}": str(v) for k, v in params(case).items()})
    # Only a successfully verified run is visible to resume.
    work = dest.with_name(dest.name + ".incomplete-" + uuid.uuid4().hex)
    work.mkdir()
    with (work / "command.log").open("w") as stream:
        subprocess.run([amd.profiler(), "--kernel-trace", "--output-format", "csv",
                        "--output-directory", str(work), "--output-file", "trace", "--",
                        str(executable(case["benchmark"]))], env=env, check=True,
                       stdout=stream, stderr=subprocess.STDOUT, timeout=120)
    row = read_sample(work, case, warmup)
    work.rename(dest)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-revision", help="GPU Benchmarks git SHA when collecting outside a checkout")
    add_warmup_argument(parser)
    parser.add_argument("--clock-mhz", type=int, default=1680)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sweep", choices=("page", "tile"), default="page")
    parser.add_argument("--plan", action="store_true", help="emit the configurations without a GPU")
    args = parser.parse_args()
    warmup = args.vector_add_warmup == "true"
    cases = list(tile_plan() if args.sweep == "tile" else plan())
    if args.plan:
        print(json.dumps(cases, indent=2))
        return
    if not args.output:
        parser.error("specify --output")
    index, pci, gpu = select_gpu(args.gpu)
    if not any(m in gpu.upper() for m in ("MI300X", "MI355X")):
        parser.error("the selected sweep is defined for MI300X or MI355X")
    output = args.output.resolve()
    configure_clock(output, gpu)
    output.mkdir(parents=True, exist_ok=True)
    files = [executable(b) for b in KERNELS]
    for benchmark in KERNELS:
        if args.sweep == "tile":
            suffixes = ("_tile.hsaco", "_tile_interleave.hsaco")
        elif benchmark == "strided_read":
            suffixes = ("_page.hsaco", "_page_nt.hsaco")
        else:
            suffixes = (".hsaco", "_nt.hsaco")
        for suffix in suffixes:
            files.append(executable(benchmark).with_name(benchmark + suffix))
    revision = args.source_revision or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        parser.error("specify a full git SHA")
    metadata = dict(timer=amd.timer(), vector_add_warmup=warmup, revision=revision, gpu=gpu, pci=pci, cases=cases, clock_mhz=args.clock_mhz, repetitions=5,
                    sha256={f.name: digest(f) for f in files},
                    profiler=subprocess.check_output([amd.profiler(), "--version"], text=True).strip())

    def sweep(sample):
        last = time.monotonic()
        samples = []
        checked = {}
        with (output / "samples.tmp").open("w", newline="") as f:
            writer = None
            for rep in range(1, 6):
                for i, case in enumerate(cases):
                    dest = output / f"case{i:03d}-r{rep}"
                    row = read_sample(dest, case, warmup) if dest.exists() else collect(case, index, dest, warmup)
                    amd.check_records([row], checked, output)
                    row["rep"] = rep
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    if amd.timer() == "wave-clock":
                        if "object_sha256" not in row:
                            raise ValueError("legacy trace in hardware-clock campaign")
                        samples.append(dict(row, case=i, repetition=rep))
                    if time.monotonic() - last >= 30:
                        print(f"{dest.name} complete", flush=True)
                        sample()
                        last = time.monotonic()
        sample()
        if samples:
            with (output / "medians.jsonl").open("w") as out:
                for record in amd.medians(samples, ("benchmark", "case"), 5):
                    record.pop("rep")
                    print(json.dumps(record), file=out)
        (output / "samples.tmp").replace(output / "samples.csv")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    with campaign_clock_log(output, pci, gpu, args.clock_mhz) as log:
        manifest = output / "metadata.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != metadata:
                raise ValueError("sweep manifest or executable changed, choose a fresh output directory")
        else:
            if any(output.glob("case*")):
                raise ValueError("missing manifest for existing samples")
            manifest.write_text(json.dumps(metadata, indent=2) + "\n")
        run_clamped(pci, gpu, args.clock_mhz, log, sweep)


if __name__ == "__main__":
    main()
