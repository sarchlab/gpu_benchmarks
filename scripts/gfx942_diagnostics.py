"""Collect matched MI300X kernel traces for the gfx942 instruction diagnostics."""

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FETCH = "instruction_fetch_interference"
BENCHMARKS = (FETCH, "scalar_atomic_service", "scalar_polling", "mfma_issue")


def cases(benchmark):
    """Expand the manifest in declared parameter order, excluding measurement controls."""
    path = ROOT / "tier1" / benchmark / "hip" / "params.json"
    spec = json.loads(path.read_text())
    axis = spec["scaling_param"]["name"]
    workload = [spec["scaling_param"], *spec["non_scaling_params"]]
    values = {p["name"]: p["values"] for p in workload if p["name"] != "vector_add_warmup"}
    seen = set()
    for group in spec.get("sweep_groups", [values]):
        if group.keys() != values.keys() or any(not set(group[k]) <= set(v) for k, v in values.items()):
            raise ValueError(f"Invalid sweep group in {path}")
        for row in itertools.product(*(group[k] for k in values)):
            if row in seen:
                continue
            seen.add(row)
            params = dict(zip(values, row))
            if benchmark == FETCH:
                kernel = FETCH
            elif benchmark == "mfma_issue":
                kernel = f"mfma_{params['dtype']}_c{params['chains']}"
            elif benchmark == "scalar_atomic_service":
                kernel = "service_" + params["operation"]
            else:
                kernel = "poll_" + params["init"]
            if kernel not in spec["kernels"]:
                raise ValueError(f"Unknown kernel {kernel}")
            args = [f"-{k.replace('_', '-')}={v}" for k, v in params.items()]
            group_x = params.get("num_waves", 1) * 64
            yield dict(benchmark=benchmark, axis=axis, params=params, args=args, kernel=kernel,
                       grid_x=group_x * params.get("num_blocks", 1), group_x=group_x)


def paired(folder, planned, rep, digest):
    """Match every verified executable output and dispatch in launch order."""
    records = []
    with (folder / "stdout.log").open() as log:
        for line in log:
            if line.startswith('{"type":"kernel"'):
                records.append(json.loads(line))
    trace, = folder.rglob("*kernel_trace.csv")
    with trace.open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["Dispatch_Id"]))
    names = {c["kernel"] for c in planned}
    hits = [i for i, row in enumerate(rows) if row["Kernel_Name"].partition("(")[0] in names]
    if len(records) != len(planned) or len(hits) != len(planned):
        raise ValueError(f"{folder}: unexpected host or kernel dispatch count")

    for case, record, i in zip(planned, records, hits):
        row = rows[i]
        start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
        dims = [int(row[f"{name}_Size_{a}"]) for name in ("Grid", "Workgroup") for a in "XYZ"]
        if (record["name"] != case["kernel"] or
                record["params"] != dict(case["params"], verification="full_cpu_v1") or
                row["Kernel_Name"].partition("(")[0] != case["kernel"] or end <= start or
                dims != [case["grid_x"], 1, 1, case["group_x"], 1, 1]):
            raise ValueError(f"{folder}: parameter, verification, kernel, geometry or time mismatch at {i}")
        previous = rows[i - 1] if i else None
        if (not previous or previous["Kernel_Name"].partition("(")[0] != "bench_warmer_kernel"
                or previous["Agent_Id"] != row["Agent_Id"] or int(previous["End_Timestamp"]) > start):
            raise ValueError(f"{folder}: missing or overlapping clock warmer at {i}")
        yield dict(benchmark=case["benchmark"], args=" ".join(case["args"]), rep=rep,
                   kernel=case["kernel"], grid_x=case["grid_x"], group_x=case["group_x"],
                   start_ns=start, end_ns=end, sha256=digest)


def profile(exe, planned, folder, rep, digest):
    folder.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("BENCH_PARAM_")}
    env.update(BENCH_PARAM_vector_add_warmup="true", BENCH_PARAM_verify="true")
    command = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "--output-directory",
               str(folder), "--output-file", "trace", "--", str(exe)]
    if exe.name == FETCH:
        case, = planned
        env.update({f"BENCH_PARAM_{k}": str(v) for k, v in case["params"].items()})
    else:
        batch = folder / "batch.txt"
        batch.write_text("".join(" ".join(map(str, c["params"].values())) + "\n" for c in planned))
        command.extend(["--batch", str(batch)])
    with (folder / "stdout.log").open("w") as log, (folder / "stderr.log").open("w") as err:
        subprocess.run(command, env=env, stdout=log, stderr=err, check=True, timeout=180)
    return list(paired(folder, planned, rep, digest))


def collect(plan, output, repetitions):
    output.mkdir(parents=True)
    (output / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n")
    fields = "benchmark args rep kernel grid_x group_x start_ns end_ns sha256".split()
    with (output / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for benchmark, rows in itertools.groupby(plan, key=lambda c: c["benchmark"]):
            exe = ROOT / "tier1" / benchmark / "hip" / benchmark
            image = exe.with_suffix(".hsaco").read_bytes()
            if not image or image not in exe.read_bytes():
                raise ValueError(f"Code object differs from the image linked into {exe}")
            digest = hashlib.sha256(image).hexdigest()
            planned = list(rows)
            for rep in range(1, repetitions + 1):
                random.Random(942 + rep).shuffle(planned)
                # Only the interference test relies on a cold instruction path.
                batches = [[c] for c in planned] if benchmark == FETCH else [planned]
                for i, batch in enumerate(batches):
                    folder = output / f"{benchmark}-{rep}-{i}"
                    writer.writerows(profile(exe, batch, folder, rep, digest))
                    f.flush()
                print(benchmark, rep, len(planned), "verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("manifest")
    run = sub.add_parser("collect")
    for mode in (plan, run):
        mode.add_argument("--benchmark", choices=BENCHMARKS)
    run.add_argument("output", type=Path)
    run.add_argument("--repetitions", type=int, default=7)
    args = parser.parse_args()
    specs = (args.benchmark,) if args.benchmark else BENCHMARKS
    rows = [c for name in specs for c in cases(name)]
    if args.action == "manifest":
        print(json.dumps(rows, indent=2))
    else:
        if not 1 <= args.repetitions <= 30:
            parser.error("repetitions must be in [1, 30]")
        collect(rows, args.output.resolve(), args.repetitions)


if __name__ == "__main__":
    main()
