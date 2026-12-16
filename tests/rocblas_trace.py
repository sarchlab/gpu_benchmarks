"""Verify the rocBLAS contract without launching a device."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier3/rocblas"))
from collect import collect, read_plan


class RocBlasTrace(unittest.TestCase):
    def test_verified_multi_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            plan_file, stdout, trace = folder/"cases.tsv", folder/"stdout", folder/"trace.csv"
            plan_file.write_text("size\toperation\ttranspose\tbatch_count\n"
                                 "64\tsgemv\tN\t1\n64\tsgemv\tT\t8\n64\tdgemm\tNT\t1\n")
            plan = read_plan(plan_file)
            events, records = [], []
            for case, name in zip(plan, ["rocblas_sgemv", "rocblas_sgemv_strided_batched", "rocblas_dgemm"]):
                events.append(dict(type="info", **case))
                events.append(dict(type="kernel", name=name, iter=0,
                                   params=dict(case, vector_add_warmup=True, verification="full")))
                for kernel in ["bench_warmer_kernel(float*)", "lt_begin", "main", "reduce", "lt_end"]:
                    i = len(records)
                    records.append(dict(Agent_Id="gpu", Queue_Id=3, Kernel_Name=kernel, Dispatch_Id=i,
                                        Start_Timestamp=i*100, End_Timestamp=i*100+20, Grid_Size_X=128,
                                        Grid_Size_Y=1, Grid_Size_Z=1, Workgroup_Size_X=64,
                                        Workgroup_Size_Y=1, Workgroup_Size_Z=1))
            with trace.open("w", newline="") as file:
                writer = csv.DictWriter(file, records[0])
                writer.writeheader()
                writer.writerows(records)

            def parse():
                stdout.write_text("\n".join(map(json.dumps, events)))
                return collect(trace, stdout, plan, 1)

            self.assertEqual([s["launch"] for s in parse()], [1, 2]*3)
            events[3]["params"]["verification"] = "sampled"
            with self.assertRaises(ValueError):
                parse()
            events[3]["params"]["verification"] = "full"
            events[3]["name"] = "rocblas_sgemv"
            with self.assertRaises(ValueError):
                parse()


if __name__ == "__main__":
    unittest.main()
