"""GPU-free manifest and multi-dispatch collection checks."""

import csv
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gfx942_diagnostics import BENCHMARKS, FETCH, cases, paired
from gfx942_diagnostics_isa import node_offset


class Diagnostics(unittest.TestCase):
    def test_indirect_gate_offset(self):
        prefix = "s_add_u32 s6, s4, "
        for value in ("0x10", "lit(0x10)"):
            self.assertEqual(node_offset(prefix + value), 16)
        for invalid in ("lit(0x10", "0x10)", "lit(0x10) junk", "lit(lit(0x10))"):
            with self.assertRaises(ValueError):
                node_offset(prefix + invalid)

    def test_manifest(self):
        counts = {FETCH: 80, "mfma_issue": 96, "scalar_atomic_service": 240, "scalar_polling": 111}
        self.assertEqual(set(counts), set(BENCHMARKS))
        for name, count in counts.items():
            plan = list(cases(name))
            self.assertEqual(len(plan), count)
            self.assertEqual(len(set(tuple(c["args"]) for c in plan)), count)
            for c in plan:
                p = c["params"]
                self.assertEqual(c["group_x"], p.get("num_waves", 1) * 64)
                self.assertEqual(c["grid_x"], c["group_x"] * p.get("num_blocks", 1))
                self.assertIn(c["axis"], p)
                self.assertNotIn("vector_add_warmup", p)

    def test_timing_controls(self):
        fetch = {(p["probe_iterations"], p["num_waves"], p["interferer_state"])
                 for p in (c["params"] for c in cases(FETCH))}
        self.assertEqual(fetch, set(itertools.product(
            [0, 8, 16, 32, 64, 96, 128, 192, 256, 512], [2, 4, 8, 16], ["hot", "cold"])))
        matrix = {(p["instructions"], p["num_waves"], p["dtype"], p["chains"])
                  for p in (c["params"] for c in cases("mfma_issue"))}
        self.assertEqual(matrix, set(itertools.product(
            [64, 256, 1024, 4096], [1, 4, 8, 16], ["fp16", "bf16", "fp8"], [1, 4])))

    def test_scalar_layouts(self):
        for n, group in itertools.product(range(1, 65), range(72)):
            self.assertEqual(group * ((65536 + n - 1) // n) >> 16, group // n)
        aligned = set()
        for case in cases("scalar_atomic_service"):
            p = case["params"]
            last = p["start_sector"] + (p["sectors"] - 1) * p["spacing_sectors"]
            self.assertLess(last, 256)
            if (p["operation"] == "dec" and p["spread"] and p["spacing_sectors"] == 1
                    and p["sectors"] == 4 and p["num_blocks"] == 1152):
                aligned.add((p["start_sector"], p["iterations"]))
        self.assertEqual(aligned, set(itertools.product(range(8), [1, 8])))
        for case in cases("scalar_polling"):
            p = case["params"]
            if p["init"] != "clean":
                self.assertLessEqual(p["num_blocks"], 16 * p["sectors"])

    def test_trace_pairing(self):
        # The two runs use the same symbol and geometry, but different loop counts.
        plan = [next(c for c in cases("mfma_issue") if c["params"]["instructions"] == n)
                for n in [256, 64]]
        logs = [dict(type="kernel", name=c["kernel"], params=dict(c["params"], verification="full_cpu_v1"))
                for c in plan]
        first = dict(Kernel_Name=plan[0]["kernel"], Dispatch_Id=3, Agent_Id=0,
                     Grid_Size_X=64, Grid_Size_Y=1, Grid_Size_Z=1,
                     Workgroup_Size_X=64, Workgroup_Size_Y=1, Workgroup_Size_Z=1,
                     Start_Timestamp=100, End_Timestamp=150)
        warm = dict(first, Kernel_Name="bench_warmer_kernel(float*)", Dispatch_Id=2,
                    Start_Timestamp=1, End_Timestamp=95)
        second_warm = dict(warm, Dispatch_Id=4, Start_Timestamp=160, End_Timestamp=220)
        second = dict(first, Dispatch_Id=5, Start_Timestamp=230, End_Timestamp=250)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def load(rows, output=logs):
                (folder / "stdout.log").write_text("".join(
                    json.dumps(entry, separators=(",", ":")) + "\n" for entry in output))
                with (folder / "trace_kernel_trace.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=first.keys())
                    writer.writeheader()
                    writer.writerows(rows)
                return list(paired(folder, plan, 3, "abc"))

            good = [second, first, warm, second_warm]
            self.assertEqual([r["start_ns"] for r in load(good)], [100, 230])
            for bad in ([first, second_warm, second], [warm, first, second],
                        [*good, second], [warm, first, second_warm, dict(second, Grid_Size_X=128)],
                        [dict(warm, End_Timestamp=101), first, second, second_warm],
                        [warm, first, second_warm, dict(second, Agent_Id=1)]):
                with self.assertRaises(ValueError):
                    load(bad)
            with self.assertRaises(ValueError):
                load(good, logs[::-1])
            logs[0]["params"]["verification"] = "skipped"
            with self.assertRaises(ValueError):
                load(good)


if __name__ == "__main__":
    unittest.main()
