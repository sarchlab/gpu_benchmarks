"""Resume complete groups of validated MI300X kernel-trace samples."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd
import tempfile

from bundle import HERE, digest, index, read_record
from cases import cases
from compile_case import save

sys.path.insert(0, str(HERE.parents[1] / "tier3/blas_common"))
from collector import groups


def pair(trace, log, records, repeats, *, warmup=False):
    reports = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    wanted = [dict(id=r["id"], repetition=i, verified=True)
              for r in records for i in range(1, repeats + 1)]
    if reports != wanted:
        raise ValueError("missing verification or unexpected case order")
    traces = groups(trace, warmup=warmup, allow_overlap=True)
    for case in records:
        for rep in range(1, repeats+1):
            sample = next(traces, None)
            if sample is None or len(sample[0]) != len(case["launches"]):
                raise ValueError(f"wrong dispatch count for {case['id']}")
            measured, gap = sample
            for pos, (target, event) in enumerate(zip(case["launches"], measured), 1):
                amd.same_binary(event, target)
                if (event["kernel"].split("(")[0] != target["trace"] or
                        event["grid"] != target["grid"] or event["workgroup"] != target["workgroup"]):
                    raise ValueError(f"wrong kernel or geometry for {case['id']}: {event}")
                yield dict(id=case["id"], size=case["size"], repetition=rep, launch=pos,
                           vector_add_warmup=warmup, warmer_gap_ns=gap, **event)
    if next(traces, None) is not None:
        raise ValueError("extra measured samples")


def build(dest):
    subprocess.run(["hipcc", f"--offload-arch={amd.target()}", "-fPIC", "-O2", "-shared",
                    str(HERE / "launch.hip"), "-o", str(dest)], check=True)


def measure(lib, bundle, dest, records, repeats, warmup):
    cmd = [amd.profiler(), "--kernel-trace", "--output-format", "csv", "-d", str(dest),
           "--", sys.executable, str(HERE / "worker.py"), str(lib), str(bundle), str(repeats)]
    cmd.extend(str(r["id"]) for r in records)
    log = dest / "runs.jsonl"
    cmd.extend(["--log", str(log)])
    with (dest / "profile.log").open("w") as stderr:
        subprocess.run(cmd, env={**os.environ, "GPUBENCH_CLOCK_OBJECTS": str(amd.objects(dest.parent)), "BENCH_PARAM_vector_add_warmup": str(warmup).lower()},
                       stdout=stderr, stderr=stderr, check=True)
    trace, = dest.rglob("*kernel_trace.csv")
    return list(pair(trace, log, records, repeats, warmup=warmup))


def versions(bundle, repeats):
    files = [HERE / name for name in ("worker.py", "launch.hip", "collect.py")]
    files += [HERE.parents[1] / name for name in ("common_hip/bench_warmup.h",
              "common_hip/hip_cuda_compat.h", "common_hip/cdna_arch.h",
              "common_python/amd_dispatch.py", "tier3/blas_common/collector.py")]
    return dict(index=digest(bundle / "index.json"), repeats=repeats,
                sources={path.name: digest(path) for path in files},
                tools={tool: subprocess.check_output([tool, "--version"], text=True)
                       for tool in (amd.profiler(), "hipcc")})


def completed_cases(folder):
    # A checksum is written only after all repetitions and dispatches paired.
    # An interrupted write has no marker and can simply be repeated.
    done = {}
    for marker in folder.glob("*.sha256"):
        path = marker.with_suffix(".jsonl")
        if not path.is_file() or digest(path) != marker.read_text() or not path.stat().st_size:
            raise ValueError(f"corrupt result: {path}")
        done[int(path.stem)] = path
    return done


def collect(bundle, out, selection, repeats, chunk, *, warmup=False):
    if not selection or repeats <= 0 or chunk <= 0:
        raise ValueError("empty selection or invalid repeats/chunk")
    data = index(bundle)
    if amd.timer() == "wave-clock" and repeats % 2 == 0:
        raise ValueError("wave-clock requires odd repeats")
    out.mkdir(parents=True, exist_ok=True)
    config = out / "run.json"
    completed = out / "completed"
    if not config.exists() and any(completed.glob("*.sha256")):
        raise ValueError("missing run.json for existing results")
    run = dict(versions(bundle, repeats), timer=amd.timer(), arch=amd.target(), vector_add_warmup=warmup)
    if config.exists() and json.loads(config.read_text()) != run:
        raise ValueError("inputs, versions, warmup or repeats changed, use a new output directory")
    save(config, json.dumps(run, sort_keys=True).encode())
    completed.mkdir(exist_ok=True)
    done = completed_cases(completed)
    if amd.timer() == "wave-clock":
        checked = {}
        for path in done.values():
            amd.check_records(map(json.loads, path.read_text().splitlines()), checked, out)
    missing = [c for c in selection if c["id"] not in done]
    lib = out / "launch.so"
    if missing:
        build(lib)
    while missing:
        count = 1
        while count < min(len(missing), chunk) and missing[count]["op"] == missing[0]["op"]:
            count += 1
        batch, missing = missing[:count], missing[count:]
        records = [read_record(bundle, data, case) for case in batch]
        dest = Path(tempfile.mkdtemp(dir=out, prefix=f"trace-{batch[0]['id']}-"))
        print(f"{batch[0]['op']} {batch[0]['id']}..{batch[-1]['id']} in {dest}", flush=True, file=sys.stderr)
        events = measure(lib, bundle, dest, records, repeats, warmup)
        if amd.timer() == "wave-clock":
            events = list(amd.medians(events, ("id", "launch"), repeats))
        for case in batch:
            result = "".join(json.dumps(e) + "\n" for e in events if e["id"] == case["id"])
            path = completed / f"{case['id']}.jsonl"
            save(path, result.encode())
            save(path.with_suffix(".sha256"), digest(path).encode())
            done[case["id"]] = path
        print(f"completed {len(selection) - len(missing)}/{len(selection)}", flush=True, file=sys.stderr)
    # Include all earlier invocations in this output directory, in case order.
    ordered = [done[i] for i in sorted(done)]
    save(out / "measurements.jsonl", b"".join(f.read_bytes() for f in ordered))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--op", choices=sorted({c["op"] for c in cases()}))
    ap.add_argument("--dsl", choices=("triton", "tlx", "flydsl"))
    ap.add_argument("--ids", type=int, nargs="+")
    ap.add_argument("--vector-add-warmup", choices=("true", "false"), default="false")
    args = ap.parse_args()
    selected = [c for c in cases() if (not args.op or c["op"] == args.op)
                and (not args.dsl or c["dsl"] == args.dsl)
                and (not args.ids or c["id"] in args.ids)]
    if args.ids and len(selected) != len(args.ids):
        ap.error("invalid case IDs")
    collect(args.bundle.resolve(), args.output.resolve(), selected, args.repeats, args.chunk,
            warmup=args.vector_add_warmup == "true")
