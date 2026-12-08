"""Test per-launch calibration against repeated names and untimed dispatches."""
import csv
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_dispatch_reference import DIMS, export, read_dispatches


class DispatchReference(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs = []
        self.sig = ["step()", 64, 1, 1, 64, 1, 1]
        (self.root / "plan.json").write_text(json.dumps([
            dict(case=1, benchmark="foo", axis="n", x=17, parameters={"block": 64, "vector_add_warmup": "true"})]))
        (self.root / "collection.json").write_text(json.dumps(dict(schema_version=1, repetitions=7)))
        for rep in range(1, 8):
            directory = self.root / str(rep)
            directory.mkdir()
            with (directory / "kernel_trace.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Agent_Id", "Queue_Id", "Dispatch_Id", "Kernel_Name", *DIMS, "Start_Timestamp", "End_Timestamp"])
                writer.writerow([1, 1, 1, "bench_warmer_kernel", *self.sig[1:], 1, 20])
                # Preserve launch order even for unsorted CSV input.
                writer.writerow([1, 1, 3, *self.sig, 500, 500 + 100 + rep])
                writer.writerow([1, 1, 2, *self.sig, 550, 550 + rep])
            self.runs.append(dict(case=1, rep=rep, status="ok", trace_dir=str(rep), traces=["kernel_trace.csv"]))
        (self.root / "runs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in self.runs))
        self.template = self.root / "template.json.gz"
        self.template.write_bytes(gzip.compress(json.dumps(dict(series=[
            dict(benchmark="foo", sample="original-sample", kind="full", axis="n", parameters={"block": 64},
                 cases=[dict(case=377, x=17, args=["-size=997"], repetitions=3,
                             measured_ns=[888], clock_warmup="stale", launches=[[*self.sig, 10000], [*self.sig, 20000]])])])).encode()))

    def test_reference(self):
        result = export(self.root, [self.template])
        c = result["series"][0]["cases"][0]
        self.assertEqual((c["repetitions"], c["args"]), (7, ["-size=997"]))
        self.assertNotIn("measured_ns", c)
        self.assertNotIn("clock_warmup", c)
        self.assertEqual(c["launches"], [[*self.sig, 4], [*self.sig, 104]])

    def test_primer_and_signature(self):
        self.assertEqual(read_dispatches(self.root, self.runs[0], [self.sig], "pointer_chasing_vector"), [101])
        with self.assertRaisesRegex(ValueError, "signature mismatch"):
            read_dispatches(self.root, self.runs[0], [self.sig], "foo")

    def test_partial_is_not_a_complete_median(self):
        (self.root / "runs.jsonl").write_text(json.dumps(self.runs[0])+"\n")
        with self.assertRaisesRegex(ValueError, "no complete"):
            export(self.root, [self.template])


if __name__ == "__main__":
    unittest.main()
