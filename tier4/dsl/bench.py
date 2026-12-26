"""gpubench single-configuration entry point, using the same native trace path."""
import json
import os
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd
from tempfile import TemporaryDirectory

from cases import MANIFEST, cases
from collect import collect


def selection():
    doc = json.loads(MANIFEST.read_text())
    params = {}
    for field in doc["non_scaling_params"]:
        value = os.getenv("BENCH_PARAM_" + field["name"], field["default"])
        params[field["name"]] = int(value) if field["type"] == "int" else value
    params["size"] = int(os.getenv("BENCH_PARAM_size", "1024"))
    if params["vector_add_warmup"] not in ("true", "false"):
        raise ValueError("vector_add_warmup must be true or false")
    requested = {k: v for k, v in params.items()
                 if k not in ("size", "op", "dsl", "vector_add_warmup") and v not in (0, "-")}
    for case in cases():
        if case["params"] == requested and all(case[k] == params[k] for k in ("op", "dsl", "size")):
            return params, case
    raise ValueError(f"not a declared configuration: {params}")


if __name__ == "__main__":
    if "GPUBENCH_ROCPROF_OUTPUT" not in os.environ:
        os.environ["GPUBENCH_TIMER"] = "rocprofv3"
    params, case = selection()
    bundle = os.getenv("DSL_BUNDLE")
    if not bundle:
        print(json.dumps(dict(type="error", message="Set DSL_BUNDLE to the compiled bundle directory")))
        raise SystemExit(1)
    with TemporaryDirectory() as temp:
        out = Path(os.getenv("GPUBENCH_ROCPROF_OUTPUT", temp)).resolve()
        collect(Path(bundle).resolve(), out, [case], 1, 1, warmup=params["vector_add_warmup"] == "true")
        events = [json.loads(line) for line in (out / "measurements.jsonl").read_text().splitlines()]
    ms = sum(amd.duration(e) for e in events) / 1e6
    print(json.dumps(dict(type="kernel", name="dsl_" + case["op"], params=params, time_ms=ms)))
    print(json.dumps(dict(type="summary", total_time_ms=ms, metrics=[])))
