"""Verify the rocSPARSE contract without launching a device."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier3/rocsparse"))
from collect import collect, read_plan, split_dispatches
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect_tier3


class RocSparseTrace(unittest.TestCase):
    def test_spgemm_runtime_copy(self):
        base = dict(size=64, operation="spgemm_numeric", pattern="banded", rhs=0, repetition=1)
        copy = dict(base, launch=1, kernel="__amd_rocclr_copyBuffer")
        numeric = dict(base, launch=2, kernel="void rocsparse::csrgemm_numeric_fill_wf_per_row_kernel")
        kernels, runtime = split_dispatches([copy, numeric])
        self.assertEqual(runtime, [copy])
        self.assertEqual(kernels, [dict(numeric, launch=1)])
        self.assertEqual(split_dispatches(kernels), (kernels, []))
        for invalid in [[copy], [copy,copy], [numeric,copy],
                        [copy,dict(numeric,kernel="other")], [dict(copy,operation="spmm")]]:
            with self.assertRaises(ValueError):
                split_dispatches(invalid)

    def test_clocked_runtime_prefix(self):
        base = dict(size=64, operation="spgemm_numeric", pattern="banded", rhs=0,
                    launch=1, object_sha256="9"*64, vector_add_warmup=False)
        plan = "size\toperation\tpattern\trhs\n64\tspgemm_numeric\tbanded\t0\n"
        with tempfile.TemporaryDirectory() as tmp:
            def mocked(cmd, **kwargs):
                if "--output-directory" in cmd:
                    root = Path(cmd[cmd.index("--output-directory")+1])
                    root.mkdir()
                    (root/"kernel_trace.csv").touch()
                elif "--runtime" in cmd:
                    prefix = [dict(base, repetition=i, kernel="__amd_rocclr_copyBuffer", duration_ns=100)
                              for i in range(1, 6)]
                    ops = [dict(base, repetition=i, kernel="numeric", duration_ns=200)
                           for i in range(1, 6)]
                    Path(cmd[cmd.index("--runtime")+1]).write_text("\n".join(map(json.dumps, prefix)))
                    return SimpleNamespace(stdout="\n".join(map(json.dumps, ops)))
                return SimpleNamespace(stdout=plan)

            with patch("collect_tier3.subprocess.run", side_effect=mocked):
                out = Path(tmp)/"clock"
                collect_tier3.collect("rocsparse", out, 5, None, "false")
                rows = list(map(json.loads, (out/"medians.jsonl").read_text().splitlines()))
                self.assertEqual([(r["launch"],r["duration_ns"]) for r in rows], [(1,100),(2,200)])
                base.pop("object_sha256")
                with self.assertRaisesRegex(ValueError, "protocol"):
                    collect_tier3.collect("rocsparse", Path(tmp)/"mixed", 5, None, "false")

    def test_verified_multi_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            plan_file, stdout, trace = folder/"cases.tsv", folder/"stdout", folder/"trace.csv"
            plan_file.write_text("size\toperation\tpattern\trhs\n"
                                 "64\tspmv\tbanded\t1\n64\tspmm\tirregular\t16\n64\tspgemm_numeric\tbanded\t0\n")
            plan = read_plan(plan_file)
            events, records = [], []
            for case, name in zip(plan, ["rocsparse_spmv", "rocsparse_spmm", "rocsparse_spgemm"]):
                events.append(dict(type="info", **case))
                events.append(dict(type="kernel", name=name, iter=0,
                                   params=dict(case, vector_add_warmup=True, verification="full")))
                for kernel in ["symbolic_or_preprocess", "bench_warmer_kernel(float*)", "lt_begin", "main", "reduce", "lt_end"]:
                    i = len(records)
                    records.append(dict(Agent_Id="gpu", Queue_Id=3, Kernel_Name=kernel, Dispatch_Id=i,
                                        Start_Timestamp=i*100, End_Timestamp=i*100+20, Grid_Size_X=128,
                                        Grid_Size_Y=1, Grid_Size_Z=1, Workgroup_Size_X=64,
                                        Workgroup_Size_Y=1, Workgroup_Size_Z=1))

            def parse():
                with trace.open("w", newline="") as file:
                    writer = csv.DictWriter(file, records[0])
                    writer.writeheader()
                    writer.writerows(records)
                stdout.write_text("\n".join(map(json.dumps, events)))
                return collect(trace, stdout, plan, 1)

            self.assertEqual([s["launch"] for s in parse()], [1, 2]*3)
            records[-3]["Kernel_Name"] = "__amd_rocclr_copyBuffer"
            records[-2]["Kernel_Name"] = "rocsparse::csrgemm_numeric_fill_wf_per_row_kernel"
            with self.assertRaisesRegex(ValueError, "runtime"):
                parse()
            runtime = folder/"runtime.jsonl"
            samples = collect(trace, stdout, plan, 1, runtime_path=runtime)
            self.assertEqual(len(samples), 5)
            self.assertEqual(samples[-1]["launch"], 1)
            self.assertEqual(json.loads(runtime.read_text())["kernel"], "__amd_rocclr_copyBuffer")
            events[3]["params"]["verification"] = "sampled"
            with self.assertRaises(ValueError):
                parse()
            events[3]["params"]["verification"] = "full"
            events[3]["name"] = "rocsparse_spmv"
            with self.assertRaises(ValueError):
                parse()


if __name__ == "__main__":
    unittest.main()
