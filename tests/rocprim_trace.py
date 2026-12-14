"""Verify rocPRIM plan setup dispatches are excluded from measured kernel traces."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier3/rocprim"))
from collect import collect, read_plan


class PrimTrace(unittest.TestCase):
    def test_plan_and_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cases, host, trace = folder/"cases.tsv", folder/"host.jsonl", folder/"trace.csv"
            cases.write_text("size\toperation\n4097\tinclusive_scan\n")
            plan = read_plan(cases)
            events = [dict(plan[0], type="info", workspace="0xabcd")]
            names = ["__amd_rocclr_copyBuffer"]
            for i in range(2):
                events.append(dict(type="kernel", name="rocprim::inclusive_scan", iter=i,
                                   params=dict(plan[0], vector_add_warmup=True, verification="full")))
                names += ["bench_warmer_kernel(float*)", "lt_begin", "init", "scan", "lt_end"]
            with trace.open("w", newline="") as file:
                records = [dict(Agent_Id="gpu", Queue_Id=1, Kernel_Name=name, Dispatch_Id=i,
                                Start_Timestamp=i*100, End_Timestamp=i*100+20, Grid_Size_X=128,
                                Grid_Size_Y=1, Grid_Size_Z=1, Workgroup_Size_X=64,
                                Workgroup_Size_Y=1, Workgroup_Size_Z=1) for i, name in enumerate(names)]
                writer = csv.DictWriter(file, records[0])
                writer.writeheader()
                writer.writerows(records)

            def parse():
                host.write_text("\n".join(map(json.dumps, events)))
                return collect(trace, host, plan, 2)

            results = parse()
            self.assertEqual([s["kernel"] for s in results], ["init", "scan"]*2)
            self.assertEqual([s["launch"] for s in results], [1,2,1,2])
            self.assertTrue(all("workspace" not in sample for sample in results))
            events[-1]["params"]["verification"] = "skipped"
            with self.assertRaises(ValueError):
                parse()


if __name__ == "__main__":
    unittest.main()
