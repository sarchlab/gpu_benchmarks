"""Check the rotated sweep, independent trace timing, and diagnostic join."""
import csv
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import unittest
from clock_fixture import clocked

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_block_handoff import DIMS, cases, collect_one, dispatches, run_binary, symbols, validate
from export_dispatch_reference import key


class BlockTest(unittest.TestCase):
    @patch.dict("os.environ", {"GPUBENCH_TIMER": "rocprofv3"})
    def test_profiler_stdout_is_not_benchmark_stdout(self):
        with tempfile.TemporaryDirectory() as tmp, patch("collect_block_handoff.BENCH", Path(tmp)):
            for name, script in (
                ("xcd_line_handoff", "echo benchmark"),
                ("rocprofv3", 'printf banner; while [ "$1" != -- ]; do shift; done; shift; exec "$@"'),
            ):
                exe = Path(tmp) / name
                exe.write_text("#!/bin/sh\n" + script + "\n")
                exe.chmod(0o700)
            for diagnostic in (False, True):
                self.assertEqual(run_binary(tmp, {"PATH": tmp + ":/bin"}, diagnostic), "benchmark\n")

    def test_sweep(self):
        matrix = list(cases())
        self.assertEqual(len(matrix), 1584)
        self.assertEqual(len({tuple(c.items()) for c in matrix}), 1584)
        self.assertEqual({c["rotation"] for c in matrix if c["consumer_buffer"] == "other"}, {0})
        path = Path(__file__).resolve().parents[1] / "tier1/xcd_line_handoff/hip/params.json"
        manifest = json.loads(path.read_text())
        group, = [g for g in manifest["sweep_groups"] if g["pattern"] == ["block_handoff"]]
        self.assertEqual(group.pop("writers_per_line"), [1])
        expected = set()
        for values in itertools.product(*group.values()):
            params = dict(zip(group, values))
            if not any(rule.items() <= params.items() for rule in manifest["exclude_non_scaling"]):
                expected.add(tuple(sorted(params.items())))
        self.assertEqual(expected, {tuple(sorted(c.items())) for c in matrix})
        for case in matrix:
            self.assertEqual(key("xcd_line_handoff", "payload_kib", 2048, case),
                             key("xcd_line_handoff", "payload_kib", 2048, dict(case, writers_per_line=1)))
        self.assertEqual(key("xcd_line_handoff", "payload_kib", 512, {}),
                         key("xcd_line_handoff", "payload_kib", 512, dict(
                             pattern="line_handoff", rotation=0, bytes_per_wave=4096, producer_op="write")))

    def test_diagnostic(self):
        case = dict(next(cases()), rotation=2)
        log = "\n".join(json.dumps(dict(type="kernel", name=s, params=dict(case, verification="full_cpu_v1")))
                        for s in symbols(case, True)) + "\n"
        chunks = "".join(f"chunk,{i},1,{(i-2)%512},{i%2}\n" for i in range(512))
        self.assertEqual(validate(log + chunks, case, True)[0]["handoff_fraction"], 0.5)
        with tempfile.TemporaryDirectory() as tmp, patch("collect_block_handoff.run_binary",
                                                        return_value=log + chunks) as run:
            for index, mode in enumerate((False, True)):
                result = collect_one(index, case, 1, 0, Path(tmp), diagnostic=True, warmup=mode)
                self.assertIs(result[0]["vector_add_warmup"], mode)
                self.assertEqual(run.call_args.args[1]["BENCH_PARAM_vector_add_warmup"], str(mode).lower())
                with self.assertRaisesRegex(ValueError, "warmup mode"):
                    collect_one(index, case, 1, 0, Path(tmp), diagnostic=True, warmup=not mode)
        with self.assertRaises(ValueError):
            validate(log + chunks.replace("0,1,510,", "0,1,511,"), case, True)

    def test_dispatches(self):
        case = next(cases())

        def trace(queue=0, warm=True):
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(["Kernel_Name", "Agent_Id", "Queue_Id", "Dispatch_Id",
                             "Start_Timestamp", "End_Timestamp", *DIMS])
            if warm:
                writer.writerow(["bench_warmer_kernel()", 1, 0, 1, 10, 30, 64, 1, 1, 64, 1, 1])
            for i, name in enumerate(symbols(case)):
                writer.writerow([name, 1, i*queue, i+2, 40+i*100, 100+i*120, 32768, 1, 1, 64, 1, 1])
            return output.getvalue()

        clock = io.StringIO()
        rows = [clocked(r) for r in csv.DictReader(io.StringIO(trace(warm=False)))]
        writer = csv.DictWriter(clock, rows[0])
        writer.writeheader()
        writer.writerows(rows)
        samples = dispatches(clock.getvalue(), case, 1, "test")
        self.assertEqual([r["duration_ns"] for r in samples], [100, 100])
        self.assertEqual([r["kernel_symbol"] for r in samples], list(symbols(case)))
        self.assertEqual([r["duration_ns"] for r in dispatches(trace(), case, 1, "test", warmup=True)], [60, 80])
        self.assertFalse(dispatches(trace(warm=False), case, 1, "test")[0]["vector_add_warmup"])
        with self.assertRaises(ValueError):
            dispatches(trace(), case, 1, "test")
        for broken in (trace(queue=2), trace(warm=False)):
            with self.assertRaises(ValueError):
                dispatches(broken, case, 1, "test", warmup=True)


if __name__ == "__main__":
    unittest.main()
