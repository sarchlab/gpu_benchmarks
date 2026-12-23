"""Check MIOpen solution metadata and pairing with synthetic dispatches."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier3/miopen"))
from collect import collect, read_plan, selection
import collector


class MIOpenTrace(unittest.TestCase):
    def test_solution_metadata(self):
        info = dict(solver="implicit_gemm", algorithm="implicit_gemm", operation="conv3d", workspace_bytes=64,
                    fallback=True, solution_id=23)
        self.assertEqual(selection(info)["solution_id"], 23)
        for bad in [dict(fallback=False), dict(workspace_bytes=-1),
                    dict(algorithm="direct"), dict(algorithm="unknown"), dict(operation="batchnorm")]:
            with self.assertRaises(ValueError):
                selection(dict(info, **bad))

    def test_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases, host, trace = root/"cases.tsv", root/"host.jsonl", root/"kernel_trace.csv"
            cases.write_text("size\toperation\tkernel_size\tsolver\n8\tconv2d\t3\tdirect\n4\tbatchnorm\t0\tnative\n")
            plan = read_plan(cases)
            events, records = [], []
            for case, algo, sid, api, names in [
                (plan[0], "direct", 85, "miopenConvolutionForwardImmediate", ["conv", "finish"]),
                (plan[1], "bn_spatial", 0, "miopenBatchNormalizationForwardInference", ["bn"]),
            ]:
                events.append(dict(case, type="info", algorithm=algo, solution_id=sid,
                                   fallback=False, workspace_bytes=0, x="0x10"))
                events.append(dict(type="kernel", name=api, iter=0,
                                   params=dict(case, vector_add_warmup=True, verification="full")))
                for name in ["bench_warmer_kernel(float*)", "lt_begin", *names, "lt_end"]:
                    i = len(records)
                    records.append(dict(Agent_Id="gpu", Queue_Id=1, Kernel_Name=name, Dispatch_Id=i,
                                        Start_Timestamp=i*100, End_Timestamp=i*100+20, Grid_Size_X=128,
                                        Grid_Size_Y=1, Grid_Size_Z=1, Workgroup_Size_X=64,
                                        Workgroup_Size_Y=1, Workgroup_Size_Z=1))
            def parse():
                with trace.open("w", newline="") as file:
                    writer = csv.DictWriter(file, records[0])
                    writer.writeheader()
                    writer.writerows(records)
                return collect(trace, host, plan, 1)

            host.write_text("\n".join(map(json.dumps, events)))
            records[2]["End_Timestamp"] = 350  # target 2 starts at 300 and ends at 320
            results = parse()
            with self.assertRaisesRegex(ValueError, "invalid dispatch order at 3"):
                list(collector.groups(trace, warmup=True))  # other callers still require serialization
            for i, field, bad in [
                (2, "Start_Timestamp", 119),  # begin ends at 120
                (3, "Start_Timestamp", 199),  # started before dispatch 2
                (3, "Dispatch_Id", 2), (3, "Queue_Id", 2), (3, "Agent_Id", "other"),
                (3, "End_Timestamp", 300), (4, "Start_Timestamp", 349),
            ]:
                with self.subTest(i=i, field=field):
                    old = records[i][field]
                    records[i][field] = bad
                    with self.assertRaises(ValueError):
                        parse()
                    records[i][field] = old
            self.assertEqual([s["solution_id"] for s in results], [85,85,0])
            self.assertEqual([s["launch"] for s in results], [1,2,1])
            self.assertTrue(all("x" not in record for record in results))


if __name__ == "__main__":
    unittest.main()
