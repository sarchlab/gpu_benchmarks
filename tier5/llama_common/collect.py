"""Run independent generation sequences with the selected AMD timer."""
import argparse
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd
import tempfile

from cases import HERE, cases, selection
from plan import check_inputs


def samples_by_dispatch(trace, warmup):
    # In long generation sequences adjacent rocprofv3 start timestamps can
    # invert. The HIP host submits on one queue. Keep its Dispatch_Id order
    # and the raw timestamps, checking every interval against both markers.
    with trace.open(newline="") as file:
        records = sorted(csv.DictReader(file), key=lambda row: int(row["Dispatch_Id"]))
    last_id = warmer = queue = None
    for row in records:
        dispatch = int(row["Dispatch_Id"])
        source = (row["Agent_Id"], row["Queue_Id"])
        symbol = row["Kernel_Name"]
        name = symbol.split("(")[0]
        start, end = amd.order(row)
        if not symbol or not all(source) or dispatch == last_id or end <= start:
            raise ValueError(f"invalid dispatch {dispatch}")
        last_id = dispatch
        if name == "bench_warmer_kernel":
            if not warmup or queue is not None:
                raise ValueError("unexpected warmer")
            warmer = (source, end)
        elif name == "lt_begin":
            if queue is not None or (warmup and (not warmer or warmer[0] != source or warmer[1] > start)):
                raise ValueError(f"bad begin marker or missing warmer at {dispatch}")
            queue = source
            begin_end = latest_end = end
            launches = []
        elif name == "lt_end":
            if source != queue or not launches or start < latest_end:
                raise ValueError(f"bad end marker at {dispatch}")
            yield launches, (launches[0]["start_ns"] - warmer[1] if warmup and "start_ns" in launches[0] else None)
            warmer = queue = None
        elif queue is not None:
            if source != queue or start < begin_end:
                raise ValueError(f"wrong queue or target before begin marker at {dispatch}")
            latest_end = max(latest_end, end)
            dims = [int(row[f"{axis}_Size_{xyz}"]) for axis in ("Grid", "Workgroup")
                    for xyz in "XYZ"]
            if min(dims) < 1:
                raise ValueError(f"invalid geometry at {dispatch}")
            launches.append(dict(kernel=symbol, **amd.timing(row),
                                 grid=dims[:3], workgroup=dims[3:]))
        else:
            # Initialization and transfers may issue kernels outside markers.
            warmer = None
    if queue is not None or warmer is not None:
        raise ValueError("incomplete sample")


def matches(op, symbol):
    actual = symbol.split("(")[0].removeprefix("void ")
    if op["trace"] in ("rmsnorm_fp16", "rmsnorm_bf16"):
        types = ("_Float16", "__fp16", "half") if op["trace"] == "rmsnorm_fp16" else (
            "__bf16", "std::bfloat16_t")
        return actual.replace(" ", "") in (
            f"aiter::rmsnorm_opus_kernel<aiter::rmsnorm_opus_traits<{t},8,false>,false>"
            for t in types)
    return actual == op["trace"]


def pair(trace, reports, plans, repeats, expected, *, warmup=False):
    samples = samples_by_dispatch(trace, warmup)
    results = iter(json.loads(line) for line in reports.read_text().splitlines())
    for plan in plans:
        count = plan["batch"]*plan["generated"]
        reference = None
        for rep in range(1, repeats+1):
            row = next(results, {})
            if (row.get("id") != plan["id"] or row.get("repetition") != rep or
                    row.get("verified") is not True or len(row["tokens"]) != count or
                    len(row["maxima"]) != count or not all(map(math.isfinite, row["maxima"])) or
                    any(not 0 <= tok < plan["vocab"] for tok in row["tokens"])):
                raise ValueError("missing or invalid output verification")
            answer = dict(tokens=row["tokens"], maxima=row["maxima"])
            if reference is not None and answer != reference:
                raise ValueError(f"nondeterministic outputs for {plan['id']}")
            reference = answer
            sample = next(samples, None)
            if sample is None or len(sample[0]) != len(plan["launches"]):
                raise ValueError(f"wrong dispatch count for {plan['id']}")
            measured, gap = sample
            for i, (op, event) in enumerate(zip(plan["launches"], measured), 1):
                amd.same_binary(event, op)
                if (not matches(op, event["kernel"]) or event["grid"] != op["grid"] or
                        event["workgroup"] != op["workgroup"]):
                    raise ValueError(f"launch {i} for {plan['id']} expected {op['trace']} got {event}")
                yield dict(event, kernel=op["trace"], id=plan["id"], launch=i, repetition=rep,
                           vector_add_warmup=warmup, warmer_gap_ns=gap)
        expected[plan["id"]] = reference
    if next(samples, None) is not None or next(results, None) is not None:
        raise ValueError("extra samples or reports")


def collect(bundle, out, selected, repeats, chunk, *, warmup=False):
    if repeats < 1 or chunk < 1:
        raise ValueError("positive repeats and chunk required")
    if amd.timer() == "wave-clock" and repeats % 2 == 0:
        raise ValueError("wave-clock requires odd repeats")
    out.mkdir(parents=True, exist_ok=True)
    run = dict(timer=amd.timer(), arch=amd.target(), vector_add_warmup=warmup, repeats=repeats, plans={}, sources={})
    run["profiler"] = subprocess.check_output([amd.profiler(), "--version"], text=True).strip()
    for filename in ("generate.hip", "collect.py", "worker.py", "graph.py", "cases.py",
                     "plan.py", "../../common_python/amd_dispatch.py"):
        run["sources"][filename] = sha256((HERE/filename).read_bytes()).hexdigest()
    for case in selected:
        key = str(case["id"])
        path = bundle/"plans"/(key+".json")
        raw = path.read_bytes()
        check_inputs(bundle, json.loads(raw))
        run["plans"][key] = sha256(raw).hexdigest()
    with (out/"run.json").open("x") as f:
        json.dump(run, f, sort_keys=True)
    lib = out/"generate.so"
    subprocess.run(["hipcc", "-O3", f"--offload-arch={amd.target()}", "-std=c++17", "-shared",
                    "-fPIC", str(HERE/"generate.hip"), "-o", str(lib)], check=True)
    expected = out/"expected"
    expected.mkdir(exist_ok=True)
    with (out/"measurements.jsonl").open("x") as measurements:
        for start in range(0, len(selected), chunk):
            batch = selected[start:start+chunk]
            ids = [str(c["id"]) for c in batch]
            folder = out/("trace-"+ids[0])
            folder.mkdir()
            print("profiling", ids, file=sys.stderr, flush=True)
            reports = folder/"runs.jsonl"
            cmd = [amd.profiler(), "--kernel-trace", "--output-format", "csv", "-d", str(folder),
                   "--", sys.executable, str(HERE/"worker.py"), str(lib), str(bundle),
                   str(reports), str(repeats), *ids]
            with (folder/"profile.log").open("w") as log:
                subprocess.run(cmd, env={**os.environ, "GPUBENCH_CLOCK_OBJECTS": str(amd.objects(out)), "BENCH_PARAM_vector_add_warmup": str(warmup).lower()},
                               check=True, stdout=log, stderr=log)
            trace, = folder.rglob("*kernel_trace.csv")
            plans = []
            for key in ids:
                raw = (bundle/"plans"/(key+".json")).read_bytes()
                if sha256(raw).hexdigest() != run["plans"][key]:
                    raise ValueError(f"plan changed during collection for {key}")
                plans.append(json.loads(raw))
            answers = {}
            rows = list(pair(trace, reports, plans, repeats, answers, warmup=warmup))
            for row in amd.medians(rows, ("id", "launch"), repeats) if amd.timer() == "wave-clock" else rows:
                print(json.dumps(row, separators=(",", ":")), file=measurements)
            measurements.flush()
            for index, answer in answers.items():
                (expected/f"{index}.json").write_text(json.dumps(answer))


def single(benchmark):
    from os import getenv
    if "GPUBENCH_ROCPROF_OUTPUT" not in os.environ:
        os.environ["GPUBENCH_TIMER"] = "rocprofv3"
    folder = getenv("LLAMA_BUNDLE")
    warmup = getenv("BENCH_PARAM_vector_add_warmup", "false")
    if not folder or warmup not in ("true", "false"):
        raise ValueError("set LLAMA_BUNDLE and use true or false for vector_add_warmup")
    spec = json.loads((HERE.parent/benchmark/"params.json").read_text())
    params = {"model_size": int(getenv("BENCH_PARAM_model_size", spec["scaling_param"]["values"][0]))}
    for p in spec["non_scaling_params"]:
        if p["name"] != "vector_add_warmup":
            value = getenv("BENCH_PARAM_"+p["name"], p["default"])
            params[p["name"]] = int(value) if p["type"] == "int" else value
    case, = [c for c in cases() if c["benchmark"] == benchmark and params.items() <= c.items()]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(getenv("GPUBENCH_ROCPROF_OUTPUT", tmp)).resolve()
        collect(Path(folder).resolve(), out, [case], 1, 1, warmup=warmup == "true")
        rows = [json.loads(line) for line in (out/"measurements.jsonl").read_text().splitlines()]
    ms = sum(amd.duration(r) for r in rows)/1e6
    print(json.dumps(dict(type="kernel", name="generate", time_ms=ms,
                          params=dict(params, vector_add_warmup=warmup == "true"))))
    print(json.dumps(dict(type="summary", total_time_ms=ms, metrics=[])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--ids", type=int, nargs="+")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--vector-add-warmup", choices=("true", "false"), default="false")
    args = ap.parse_args()
    collect(args.bundle.resolve(), args.output.resolve(), selection(args.ids), args.repeats, args.chunk,
            warmup=args.vector_add_warmup == "true")
