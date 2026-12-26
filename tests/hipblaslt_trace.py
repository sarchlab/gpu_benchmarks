"""Exercise trace and host-log checks without a GPU."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from clock_fixture import clocked

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier3/hipblaslt_gemm"))
from collect import collect, read_plan
from cases import fields, rows


class TraceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.trace = base / "kernel_trace.csv"
        self.log = base / "stdout"
        self.gaps = base / "gaps.csv"
        self.plan = base / "plan.tsv"
        self.plan.write_text("\t".join(fields) + "\n" + "\t".join(map(str, rows[0])) + "\n")
        case = dict(zip(fields, rows[0]))
        self.events = [dict(case, type="info")] + [
            dict(type="kernel", name="hipblasLtMatmul", iter=i,
                 params=dict(case, verification="sampled", vector_add_warmup=True))
            for i in range(2)]
        self.records = []
        for i, kernel in enumerate(["bench_warmer_kernel(float*)", "lt_begin", "gemm",
                                    "fixup", "lt_end"]*2):
            record = dict(Agent_Id="GPU", Queue_Id=1, Kernel_Name=kernel, Dispatch_Id=i,
                          Start_Timestamp=i*100, End_Timestamp=i*100+80)
            for axis in ("Grid", "Workgroup"):
                record.update({f"{axis}_Size_{d}":v for d,v in zip("XYZ", [256, 2, 1])})
            self.records.append(record)

    def parse(self):
        self.log.write_text("".join(json.dumps(e) + "\n" for e in self.events))
        with self.trace.open("w", newline="") as out:
            writer = csv.DictWriter(out, self.records[0])
            writer.writeheader()
            writer.writerows(reversed(self.records))
        return collect(self.trace, self.log, read_plan(self.plan), 2, self.gaps)

    def test_clocked_launches(self):
        self.records = [clocked(r) for r in self.records]
        rows = self.parse()
        self.assertEqual([(r["launch"], r["duration_ns"]) for r in rows], [(1, 100), (2, 100)]*2)
        self.records[-2]["Object_SHA256"] = "1"*64
        with self.assertRaisesRegex(ValueError, "sequence changed"):
            self.parse()

    def test_physical_launches(self):
        pairs = self.parse()
        self.assertEqual([(p["repetition"],p["launch"],p["kernel"]) for p in pairs],
                         [(1,1,"gemm"),(1,2,"fixup"),(2,1,"gemm"),(2,2,"fixup")])
        self.assertEqual(pairs[0]["grid"], [256, 2, 1])
        self.assertEqual(pairs[-1]["end_ns"], 880)
        self.assertTrue(self.gaps.read_text().splitlines()[-1].endswith(",120"))

    def test_unwarmed_sweep(self):
        for record in self.events[1:]:
            record["params"]["vector_add_warmup"] = False
        with self.assertRaises(ValueError):
            self.parse()
        self.records = [r for r in self.records if not r["Kernel_Name"].startswith("bench_warmer")]
        self.assertEqual([r["vector_add_warmup"] for r in self.parse()], [False]*4)
        self.assertEqual(len(self.gaps.read_text().splitlines()), 1)  # header only
        for mode in (True, None, "false", 0):
            self.events[2]["params"]["vector_add_warmup"] = mode
            with self.assertRaises(ValueError):
                self.parse()

    def test_reject_invalid_initial_warmup(self):
        for value in (None, "false", 0, 1):
            self.events[1]["params"]["vector_add_warmup"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "repetition 1"):
                self.parse()

    def test_reject_unverified(self):
        self.events[2]["params"]["verification"] = "skipped"
        with self.assertRaises(ValueError):
            self.parse()

    def test_reject_missing_or_changed_dispatches(self):
        for i, field, bad in [(5, "Kernel_Name", "unrelated"),
                              (5, "Agent_Id", "wrong GPU"),
                              (7, "Grid_Size_X", 128),
                              (7, "Dispatch_Id", 8),
                              (7, "End_Timestamp", 810),
                              (8, "Kernel_Name", "other"),
                              (9, "Kernel_Name", "no end")]:
            with self.subTest(i=i, field=field):
                old = self.records[i][field]
                self.records[i][field] = bad
                with self.assertRaises(ValueError):
                    self.parse()
                self.records[i][field] = old


if __name__ == "__main__":
    unittest.main()
