#!/usr/bin/env python3
"""Report the verified target's GPU kernel trace duration to gpubench."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    program = Path(sys.argv[0]).resolve()
    os.chdir(program.parent)
    executable = str(program) + ".bin"
    command = [executable, program.name]
    if sys.argv[1:] == ["--batch"]:
        os.environ.setdefault("BENCH_PARAM_vector_add_warmup", "false")
        os.execv(executable, command)
    if len(sys.argv) != 1:
        raise ValueError("expected no arguments or --batch")
    wide = program.name == "wide_memory"
    variant = "dwords_per_lane" if wide else "burst"
    layout = "lane_stride_bytes" if wide else "footprint"
    scale = "rounds" if wide else "instructions_per_lane"
    defaults = {"operation": "read", variant: 1, "num_waves": 1, layout: 4 if wide else "per_group",
                scale: 1 if wide else 64, "vector_add_warmup": "false"}
    params = {key: type(value)(os.getenv("BENCH_PARAM_" + key, value)) for key, value in defaults.items()}
    if params["vector_add_warmup"] not in ("true", "false"):
        raise ValueError("vector_add_warmup must be true or false")
    case = " ".join(str(params[key]) for key in ("operation", variant, "num_waves", layout, scale))
    # The full-suite collector retains this wrapper's own trace instead of
    # nesting a second profiler around it.
    with tempfile.TemporaryDirectory() as scratch:
        raw = os.getenv("GPUBENCH_ROCPROF_OUTPUT") or scratch
        profiler = os.getenv("GPUBENCH_CLOCK_COLLECTOR") or "rocprofv3"
        proc = subprocess.run([profiler, "--kernel-trace", "-f", "csv", "-d", raw, "--", *command],
                              input=case+"\n", text=True, capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr + proc.stdout)
        verified = [line.split() for line in proc.stdout.splitlines() if line.startswith("OK 0 ")]
        if len(verified) != 1 or verified[0][3:] != case.split():
            raise RuntimeError("missing matching verified dispatch")
        symbol = verified[0][2]
        paths = list(Path(raw).rglob("*kernel_trace.csv"))
        if len(paths) != 1:
            raise ValueError("expected one kernel trace")
        with paths[0].open() as f:
            events = [r for r in csv.DictReader(f) if r["Kernel_Name"].split("(")[0].strip() == symbol]
        if len(events) != 1:
            raise ValueError("expected one target dispatch")
        ns = (int(events[0]["Duration_ns"]) if "Duration_ns" in events[0] else
              int(events[0]["End_Timestamp"]) - int(events[0]["Start_Timestamp"]))
        if ns <= 0:
            raise ValueError("invalid target timestamps")
    print(json.dumps({"type": "kernel", "name": symbol, "time_ms": ns/1e6, "params": params}))
    print(json.dumps({"type": "summary", "total_time_ms": ns/1e6}))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError) as err:
        print(json.dumps({"type": "error", "severity": "fatal", "message": str(err)}))
        sys.exit(1)
