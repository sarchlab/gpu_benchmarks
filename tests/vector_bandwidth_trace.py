#!/usr/bin/env python3
"""Check trace-derived gpubench output without requiring ROCm."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "common_hip/vector_bandwidth/trace.py"
PROFILER = '''#!/usr/bin/env python3
import csv, os, pathlib, sys
case = sys.stdin.read().strip()
fault = os.environ.get("FAULT", "")
symbol = "wide_write_x3"
print("OK 0", symbol, case if fault != "wrong case" else "other")
out = pathlib.Path(sys.argv[sys.argv.index("-d") + 1]) / "device_kernel_trace.csv"
with out.open("w") as f:
    w = csv.writer(f)
    w.writerow(["Other" if fault == "missing column" else "Kernel_Name", "Start_Timestamp", "End_Timestamp"])
    if os.getenv("BENCH_PARAM_vector_add_warmup") == "true":
        w.writerow(["bench_warmer_kernel()", 0, 200000000])
    for _ in range(0 if fault == "no target" else 2 if fault == "two targets" else 1):
        w.writerow([symbol, 300000000, 301250000])
'''


class TraceTest(unittest.TestCase):
    def test_batch_warmup(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrapper = Path(tmp) / "wide_memory"
            shutil.copy(SOURCE, wrapper)
            executable = wrapper.with_suffix(".bin")
            executable.write_text('#!/bin/sh\necho "$BENCH_PARAM_vector_add_warmup"\n')
            executable.chmod(0o755)
            for setting, expected in ((None, "false"), ("true", "true"), ("false", "false")):
                with self.subTest(setting=setting):
                    env = os.environ.copy()
                    env.pop("BENCH_PARAM_vector_add_warmup", None)
                    if setting is not None:
                        env["BENCH_PARAM_vector_add_warmup"] = setting
                    result = subprocess.check_output(["python3", wrapper, "--batch"], env=env, text=True)
                    self.assertEqual(result.strip(), expected)

    def test_target_selection_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            wrapper = path / "wide_memory"
            shutil.copy(SOURCE, wrapper)
            profiler = path / "rocprofv3"
            profiler.write_text(PROFILER)
            profiler.chmod(0o755)
            params = dict(operation="write", dwords_per_lane=3, lane_stride_bytes=12,
                          num_waves=2, rounds=8, vector_add_warmup="true")
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"])
            env.update({"BENCH_PARAM_" + key: str(value) for key, value in params.items()})
            saved = path / "saved"
            saved.mkdir()
            proc = subprocess.run(["python3", wrapper], env=dict(env, GPUBENCH_ROCPROF_OUTPUT=str(saved)),
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout)
            self.assertIn("wide_write_x3", (saved / "device_kernel_trace.csv").read_text())
            unconfigured = env.copy()
            unconfigured.pop("BENCH_PARAM_vector_add_warmup")
            default = subprocess.check_output(["python3", wrapper], env=unconfigured, text=True)
            self.assertEqual(json.loads(default.splitlines()[0])["params"]["vector_add_warmup"], "false")
            for fault in ("", "no target", "two targets", "missing column", "wrong case"):
                with self.subTest(fault=fault):
                    proc = subprocess.run(["python3", wrapper], env=dict(env, FAULT=fault),
                                          capture_output=True, text=True)
                    events = [json.loads(line) for line in proc.stdout.splitlines()]
                    if fault:
                        self.assertNotEqual(proc.returncode, 0)
                        self.assertEqual([e["type"] for e in events], ["error"])
                        self.assertEqual(events[0]["severity"], "fatal")
                    else:
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                        self.assertEqual(events, [
                            dict(type="kernel", name="wide_write_x3", time_ms=1.25, params=params),
                            dict(type="summary", total_time_ms=1.25)])


if __name__ == "__main__":
    unittest.main()
