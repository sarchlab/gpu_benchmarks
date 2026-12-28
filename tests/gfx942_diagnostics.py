"""GPU-free manifest and multi-dispatch collection checks."""

import csv
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from clock_fixture import clocked

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import gfx942_diagnostics
from scripts.gfx942_diagnostics import BENCHMARKS, FETCH, RETURNS, add_placements, cases, paired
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

    def test_memory_return_matrix(self):
        serial = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
        burst = [0, 1, 2, 3, 4, 5, 6, 8, 12, 14]
        states = ["cold", "hot"]
        paths = ["scalar", "vector"]
        expected = set(itertools.product(serial, ["wave"], paths, [2, 4, 8, 16], [0], states))
        expected.update(itertools.product(serial, ["wave"], ["vector"], [2], [1, 4, 16, 32], states))
        expected.update(itertools.product(serial, ["group"], paths, [2], [0], states))
        expected.update(itertools.product(burst, ["burst"], ["vector"], [1], [0, 1], states))
        plan = list(cases(RETURNS))
        self.assertEqual(len(plan), 320)
        self.assertEqual({tuple(c["params"].values()) for c in plan}, expected)
        for c in plan:
            p = c["params"]
            self.assertEqual(c["axis"], "probe_loads")
            self.assertEqual(c["grid_x"], p["num_waves"] * 64)
            self.assertEqual(c["group_x"], 64 if p["mode"] == "group" else c["grid_x"])
            self.assertEqual(c["kernel"], "return_burst" if p["mode"] == "burst" else "return_" + p["path"])

    def test_placement_records(self):
        start = 2**58
        first = dict(hw_id=0x300, xcc_id=1, end_hw_id=0x313, end_xcc_id=1,
                     begin_tick=str(start), end_tick=str(start + 20))
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "stdout.log"

            def run(second):
                kernel = dict(type="kernel", name="observe_vector")
                placement = dict(type="placement", waves=[first, second])
                log.write_text("\n".join(json.dumps(e, separators=(",", ":")) for e in [kernel, placement]))
                result = dict(kernel="observe_vector")
                add_placements([result], log)
                return result

            # Changing SIMD slots, group ID or reserved XCC bits preserves the physical CU.
            other = dict(first, hw_id=0x103ff, xcc_id=0xf1, begin_tick=str(start + 10))
            a = run(other)
            self.assertTrue(a["stable_cus"])
            self.assertFalse(a["distinct_cus"])
            self.assertEqual(a["overlap_ticks"], 10)
            self.assertEqual(a["wg1_xcc_id"], 0xf1)
            # Include SE_ID[2] and the low four bits of XCC_ID.
            for second in (dict(other, hw_id=0x8300, end_hw_id=0x8300),
                           dict(other, xcc_id=9, end_xcc_id=9)):
                b = run(second)
                self.assertTrue(b["stable_cus"] and b["distinct_cus"])
            self.assertFalse(run(dict(other, end_hw_id=0x400))["stable_cus"])
            c = run(dict(first, begin_tick=str(start + 21), end_tick=str(start + 30)))
            self.assertEqual(c["overlap_ticks"], 0)
            with self.assertRaises(ValueError):
                run(dict(first, end_tick="1"))
            with self.assertRaises(ValueError):
                add_placements([{}, {}], log)
            run(first)
            with self.assertRaises(ValueError):
                add_placements([dict(kernel="observe_scalar")], log)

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

    def test_process_per_case_and_repetition(self):
        plan = list(cases("mfma_issue"))[:2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root/"tier1/mfma_issue/hip/mfma_issue"
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"image")
            exe.with_suffix(".hsaco").write_bytes(b"image")
            with patch.object(gfx942_diagnostics, "ROOT", root), \
                    patch.dict("os.environ", GPUBENCH_TIMER="rocprofv3"), \
                    patch("subprocess.run") as run, patch.object(gfx942_diagnostics, "paired") as paired_samples:
                paired_samples.return_value = []
                gfx942_diagnostics.collect(plan, root/"results", 3)
            self.assertEqual(run.call_count, 6)
            self.assertEqual(paired_samples.call_count, 6)
            for command, parsed in zip(run.call_args_list, paired_samples.call_args_list):
                self.assertNotIn("--batch", command.args[0])
                case, = parsed.args[1]
                for k, v in case["params"].items():
                    self.assertEqual(command.kwargs["env"]["BENCH_PARAM_" + k], str(v))
            for rep in (1, 2, 3):
                self.assertCountEqual([p.args[1][0] for p in paired_samples.call_args_list
                                       if p.args[2] == rep], plan)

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

            def load(rows, output=logs, warmup=True):
                (folder / "stdout.log").write_text("".join(
                    json.dumps(entry, separators=(",", ":")) + "\n" for entry in output))
                with (folder / "trace_kernel_trace.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
                return list(paired(folder, plan, 3, "abc", warmup))

            good = [second, first, warm, second_warm]
            self.assertEqual([r["duration_ns"] for r in load(list(map(clocked, good)))], [100, 100])
            self.assertEqual([r["start_ns"] for r in load(good)], [100, 230])
            self.assertFalse(load([second, first], warmup=False)[0]["vector_add_warmup"])
            with self.assertRaises(ValueError):
                load(good, warmup=False)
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
