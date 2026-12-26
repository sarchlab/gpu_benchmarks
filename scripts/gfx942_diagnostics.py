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
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common_python"))
import amd_dispatch as amd

if __package__:
    from .mi300x_selection import select_cases
else:
    from mi300x_selection import select_cases

ROOT = Path(__file__).resolve().parents[1]
FETCH = "instruction_fetch_interference"
RETURNS = "memory_return_interference"
# Keep the original four-family reference manifest stable. Returns has its own sweep.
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
            elif benchmark == RETURNS:
                kernel = "return_burst" if params["mode"] == "burst" else "return_" + params["path"]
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
            grid_x = group_x * params.get("num_blocks", 1)
            if benchmark == RETURNS and params["mode"] == "group":
                group_x = 64
            yield dict(benchmark=benchmark, axis=axis, params=params, args=args, kernel=kernel,
                       grid_x=grid_x, group_x=group_x)


def paired(folder, planned, rep, digest, warmup=False):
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
    if not warmup and any(row["Kernel_Name"].partition("(")[0] == "bench_warmer_kernel" for row in rows):
        raise ValueError(f"{folder}: unexpected clock warmer")
    hits = [i for i, row in enumerate(rows) if row["Kernel_Name"].partition("(")[0] in names]
    if len(records) != len(planned) or len(hits) != len(planned):
        raise ValueError(f"{folder}: unexpected host or kernel dispatch count")

    for case, record, i in zip(planned, records, hits):
        row = rows[i]
        start, end = amd.order(row)
        dims = [int(row[f"{name}_Size_{a}"]) for name in ("Grid", "Workgroup") for a in "XYZ"]
        if (record["name"] != case["kernel"] or
                record["params"] != dict(case["params"], verification="full_cpu_v1") or
                row["Kernel_Name"].partition("(")[0] != case["kernel"] or end <= start or
                dims != [case["grid_x"], 1, 1, case["group_x"], 1, 1]):
            raise ValueError(f"{folder}: parameter, verification, kernel, geometry or time mismatch at {i}")
        previous = rows[i - 1] if i else None
        if warmup and (not previous or previous["Kernel_Name"].partition("(")[0] != "bench_warmer_kernel"
                or previous["Agent_Id"] != row["Agent_Id"] or amd.order(previous)[1] > start):
            raise ValueError(f"{folder}: missing or overlapping clock warmer at {i}")
        yield dict(benchmark=case["benchmark"], args=" ".join(case["args"]), rep=rep,
                   kernel=case["kernel"], grid_x=case["grid_x"], group_x=case["group_x"],
                   **amd.timing(row), sha256=digest, vector_add_warmup=warmup)


PLACEMENT_FIELDS = ("hw_id", "xcc_id", "end_hw_id", "end_xcc_id", "begin_tick", "end_tick")


def location(wave, prefix=""):
    # MI300 ISA section 3.12, tables 6 and 7. Ignore wave/SIMD slots
    # and reserved XCC bits. Retain every SE bit as well as SH and CU.
    return wave[prefix + "xcc_id"] & 0xf, (wave[prefix + "hw_id"] >> 8) & 0xff


def add_placements(records, log):
    """Attach both physical identifiers and the overlap in device ticks."""
    with log.open() as handle:
        entries = [json.loads(line) for line in handle
                   if line.startswith(('{"type":"kernel"', '{"type":"placement"'))]
    if len(entries) != 2 * len(records):
        raise ValueError("missing or duplicate placement record")
    for record, kernel, placement in zip(records, entries[::2], entries[1::2]):
        if kernel.get("name") != record["kernel"] or placement["type"] != "placement":
            raise ValueError("placement does not follow its kernel")
        waves = placement["waves"]
        if len(waves) != 2:
            raise ValueError("expected two workgroups")
        for i, wave in enumerate(waves):
            for field in PLACEMENT_FIELDS:
                record[f"wg{i}_{field}"] = int(wave[field])
            if record[f"wg{i}_begin_tick"] > record[f"wg{i}_end_tick"]:
                raise ValueError("invalid placement timestamps")
        record["stable_cus"] = all(location(w) == location(w, "end_") for w in waves)
        record["distinct_cus"] = location(waves[0]) != location(waves[1])
        start = max(record["wg0_begin_tick"], record["wg1_begin_tick"])
        end = min(record["wg0_end_tick"], record["wg1_end_tick"])
        record["overlap_ticks"] = max(0, end - start)


def profile(exe, planned, folder, rep, digest, observe, warmup):
    folder.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("BENCH_PARAM_")}
    env.update(BENCH_PARAM_vector_add_warmup=str(warmup).lower(), BENCH_PARAM_verify="true")
    env.setdefault("GPUBENCH_CLOCK_OBJECTS", str(folder.parent / "objects"))
    command = [amd.profiler(), "--kernel-trace", "--output-format", "csv", "--output-directory",
               str(folder), "--output-file", "trace", "--", str(exe)]
    if observe:
        command.append("--observe")
    if exe.name == FETCH:
        case, = planned
        env.update({f"BENCH_PARAM_{k}": str(v) for k, v in case["params"].items()})
    else:
        batch = folder / "batch.txt"
        batch.write_text("".join(" ".join(map(str, c["params"].values())) + "\n" for c in planned))
        command.extend(["--batch", str(batch)])
    with (folder / "stdout.log").open("w") as log, (folder / "stderr.log").open("w") as err:
        subprocess.run(command, env=env, stdout=log, stderr=err, check=True, timeout=180)
    results = list(paired(folder, planned, rep, digest, warmup))
    if observe:
        add_placements(results, folder / "stdout.log")
    return results


def collect(plan, output, repetitions, observe=False, warmup=False):
    if observe:
        plan = [dict(c, kernel="observe_" + c["params"]["path"])
                for c in plan if c["params"]["mode"] == "group"]
    output.mkdir(parents=True)
    (output / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n")
    (output / "metadata.json").write_text(json.dumps(dict(timer=amd.timer(), vector_add_warmup=warmup, repetitions=repetitions)) + "\n")
    fields = "benchmark args rep kernel grid_x group_x start_ns end_ns sha256 vector_add_warmup".split()
    clock = amd.timer() == "wave-clock"
    if clock:
        fields = [k for k in fields if k not in ("start_ns", "end_ns")]
        fields += ["duration_ns", *amd.IDENTITY]
    if observe:
        fields += [f"wg{i}_{k}" for i in range(2) for k in PLACEMENT_FIELDS]
        fields += ["stable_cus", "distinct_cus", "overlap_ticks"]
    filename = "placement.csv" if observe else "results.csv"
    with (output / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for benchmark, rows in itertools.groupby(plan, key=lambda c: c["benchmark"]):
            exe = ROOT / "tier1" / benchmark / "hip" / benchmark
            image = exe.with_suffix(".hsaco").read_bytes()
            if not image or image not in exe.read_bytes():
                raise ValueError(f"Code object differs from the image linked into {exe}")
            digest = hashlib.sha256(image).hexdigest()
            planned = list(rows)
            samples = []
            for rep in range(1, repetitions + 1):
                random.Random(942 + rep).shuffle(planned)
                # Only fetch interference relies on a cold instruction path.
                batches = [[c] for c in planned] if benchmark == FETCH else [planned]
                for i, batch in enumerate(batches):
                    folder = output / f"{benchmark}-{rep}-{i}"
                    measured = profile(exe, batch, folder, rep, digest, observe, warmup)
                    if clock and any(r.get("source_sha256") != digest for r in measured):
                        raise ValueError("measured object differs from linked diagnostic")
                    writer.writerows(measured)
                    if clock and not observe:
                        samples.extend(dict(r, repetition=r["rep"]) for r in measured)
                    f.flush()
                print(benchmark, rep, len(planned), "verified", flush=True)
            if samples:
                with (output / (benchmark + "-medians.jsonl")).open("w") as med:
                    for event in amd.medians(samples, ("benchmark", "args"), repetitions):
                        event.pop("rep")
                        print(json.dumps(event), file=med)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("manifest")
    run = sub.add_parser("collect")
    for mode in (plan, run):
        mode.add_argument("--full", action="store_true", help="use all diagnostic configurations")
        mode.add_argument("--benchmark", choices=(*BENCHMARKS, RETURNS))
    placement = sub.add_parser("placement", help="separate memory-return workgroup placement pass")
    placement.set_defaults(benchmark=RETURNS, full=True)
    for mode in (run, placement):
        mode.add_argument("output", type=Path)
        mode.add_argument("--vector-add-warmup", choices=("true", "false"), default="false")
        mode.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    specs = (args.benchmark,) if args.benchmark else BENCHMARKS
    rows = list(select_cases((c for name in specs for c in cases(name)), full=args.full))
    if args.action == "manifest":
        print(json.dumps(rows, indent=2))
    else:
        if not 1 <= args.repetitions <= 30:
            parser.error("repetitions must be in [1, 30]")
        if amd.timer() == "wave-clock" and args.repetitions % 2 == 0:
            parser.error("wave-clock requires odd repetitions")
        collect(rows, args.output.resolve(), args.repetitions, observe=args.action == "placement",
                warmup=args.vector_add_warmup == "true")


if __name__ == "__main__":
    main()
