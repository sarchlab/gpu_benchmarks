"""Exercise AITER dispatch validation with synthetic rocprofv3 CSV rows."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier3/aiter_rmsnorm"))
from collect import collect, geometry, read_plan


class TraceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        plan = self.root / "cases.tsv"
        plan.write_text("rows\thidden\tdtype\tmode\n255\t4095\tbf16\tadd\n")
        self.plan = read_plan(plan)
        params = dict(self.plan[0], verification="sampled", vector_add_warmup=True)
        self.events = [dict(type="kernel", name="aiter_rmsnorm", iter=i, params=params)
                       for i in range(2)]
        target = "void aiter::rmsnorm_opus_kernel<aiter::rmsnorm_opus_traits<__bf16, 1, false>, true>(void*)"
        self.records = []
        for i, kernel in enumerate(["bench_warmer_kernel(float*)", target] * 2):
            self.records.append(dict(Agent_Id=1, Kernel_Name=kernel, Dispatch_Id=i,
                                     Start_Timestamp=i*100, End_Timestamp=i*100+80,
                                     Grid_Size_X=16384, Grid_Size_Y=4, Grid_Size_Z=1,
                                     Workgroup_Size_X=256, Workgroup_Size_Y=4, Workgroup_Size_Z=1))

    def run_trace(self):
        trace, log = self.root/"trace.csv", self.root/"runs.jsonl"
        with trace.open("w", newline="") as f:
            writer = csv.DictWriter(f, self.records[0])
            writer.writeheader()
            writer.writerows(reversed(self.records))
        log.write_text("".join(json.dumps(e) + "\n" for e in self.events))
        return collect(trace, log, self.plan, 2)

    def test_good(self):
        result = self.run_trace()
        self.assertEqual([(x["repetition"], x["start_ns"]) for x in result], [(1, 100), (2, 300)])

    def test_unwarmed_sweep(self):
        for event in self.events:
            event["params"]["vector_add_warmup"] = False
        with self.assertRaises(ValueError):
            self.run_trace()
        self.records = self.records[1::2]
        self.assertEqual([x["vector_add_warmup"] for x in self.run_trace()], [False, False])

    def test_rocm_10_2_bfloat16_name(self):
        for row in self.records[1::2]:
            row["Kernel_Name"] = row["Kernel_Name"].replace("__bf16", "std::bfloat16_t")
        self.assertEqual(len(self.run_trace()), 2)

    def test_geometry(self):
        for rows, grid, block in [(1, [64,1,1], [64,1,1]), (255, [1024,16,1], [64,16,1]),
                                  (256, [4096,4,1], [64,4,1]), (257, [4160,4,1], [64,4,1])]:
            self.assertEqual(geometry(dict(rows=rows, hidden=1024)), (grid, block))

    def test_unverified(self):
        self.events[0]["params"]["verification"] = "skipped"
        with self.assertRaises(ValueError):
            self.run_trace()

    def test_invalid_sample(self):
        for index, key, value in [(0, "Agent_Id", 2), (0, "End_Timestamp", 110),
                                  (3, "Grid_Size_X", 256), (3, "Workgroup_Size_Y", 1),
                                  (0, "Kernel_Name", "other"), (3, "Kernel_Name", "other"),
                                  (3, "Kernel_Name", self.records[3]["Kernel_Name"].replace("__bf16", "half")),
                                  (3, "Kernel_Name", self.records[3]["Kernel_Name"].replace("true", "false"))]:
            with self.subTest(index=index, key=key, value=value):
                old = self.records[index][key]
                self.records[index][key] = value
                with self.assertRaises(ValueError):
                    self.run_trace()
                self.records[index][key] = old


if __name__ == "__main__":
    unittest.main()
