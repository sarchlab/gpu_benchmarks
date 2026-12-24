"""Test per-launch calibration against repeated names and untimed dispatches."""
import csv
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_dispatch_reference import DIMS, export, key, read_dispatches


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
                             measured_ns=[888], clock_warmup="vector_add", launches=[[*self.sig, 10000], [*self.sig, 20000]])])])).encode()))

    def test_reference(self):
        result = export(self.root, [self.template])
        c = result["series"][0]["cases"][0]
        self.assertEqual((c["repetitions"], c["args"]), (7, ["-size=997"]))
        self.assertNotIn("measured_ns", c)
        self.assertNotIn("clock_warmup", c)
        self.assertEqual(c["launches"], [[*self.sig, 4], [*self.sig, 104]])

    def test_unwarmed_reference_and_unexpected_warmer(self):
        plan = self.root / "plan.json"
        configs = json.loads(plan.read_text())
        configs[0]["parameters"]["vector_add_warmup"] = "false"
        plan.write_text(json.dumps(configs))
        for run in self.runs:
            trace = self.root / run["trace_dir"] / "kernel_trace.csv"
            lines = trace.read_text().splitlines(keepends=True)
            trace.write_text("".join([lines[0], *lines[2:]]))
        with self.assertRaisesRegex(ValueError, "warmup disagrees"):
            export(self.root, [self.template])
        with gzip.open(self.template, "rt") as f:
            template = json.load(f)
        template["series"][0]["cases"][0]["clock_warmup"] = "none"
        self.template.write_bytes(gzip.compress(json.dumps(template).encode()))
        result = export(self.root, [self.template])
        self.assertFalse(result["series"][0]["cases"][0]["vector_add_warmup"])
        with trace.open("a") as f:
            csv.writer(f).writerow([1, 1, 4, "bench_warmer_kernel", *self.sig[1:], 701, 800])
        with self.assertRaisesRegex(ValueError, "unexpected vector-add warmer"):
            export(self.root, [self.template])

    def test_warmers_before_multiple_targets(self):
        run = self.runs[0]
        trace = self.root / run["trace_dir"] / run["traces"][0]
        header = trace.read_text().splitlines()[0]
        a, b = [["stage_" + name, *self.sig[1:]] for name in ("a", "b")]
        warmer = ["bench_warmer_kernel", *self.sig[1:]]
        first = [1, 1, 1, *warmer, 1, 19]
        second = [1, 1, 3, *warmer, 33, 49]

        def read(*extra):
            with trace.open("w", newline="") as f:
                f.write(header + "\n")
                csv.writer(f).writerows([*extra, [1, 1, 2, *a, 20, 32], [1, 1, 4, *b, 50, 72]])
            return read_dispatches(self.root, run, [a, b], "foo")

        self.assertEqual(read(first, second), ([12, 22], True))
        self.assertEqual(read(first), ([12, 22], True))
        self.assertEqual(read(), ([12, 22], False))
        with self.assertRaisesRegex(ValueError, "before the first target"):
            read(second)
        with self.assertRaisesRegex(ValueError, "unexpected vector-add warmer"):
            read(first, [2, *second[1:]])
        with self.assertRaisesRegex(ValueError, "unexpected vector-add warmer"):
            read(first, [1, 1, 5, *warmer, 73, 80])

    def test_primer_and_signature(self):
        self.assertEqual(read_dispatches(self.root, self.runs[0], [self.sig], "pointer_chasing_vector"), ([101], True))
        with self.assertRaisesRegex(ValueError, "signature mismatch"):
            read_dispatches(self.root, self.runs[0], [self.sig], "foo")

    def test_dispatch_variants_preserve_order(self):
        run = self.runs[0]
        path = self.root / run["trace_dir"] / run["traces"][0]
        target = ["one_read", 64, 64, 1, 16, 16, 1]
        records = [[1, 1, i, *target, 100*i, 101*i] for i in range(1, 17)]

        def read(rows):
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Agent_Id", "Queue_Id", "Dispatch_Id", "Kernel_Name", *DIMS,
                            "Start_Timestamp", "End_Timestamp"])
                w.writerows(rows)
            return read_dispatches(self.root, run, [target]*16, "dispatch_variants")

        self.assertEqual(read(reversed(records)), (list(range(1, 17)), False))
        for rows in (records[1:], records + [records[0]],
                     records + [[1, 1, 17, "same_end", *target[1:], 1700, 1717]],
                     [[1, 1, 1, "one_read", 32, *target[2:], 100, 101], *records[1:]]):
            with self.assertRaises(ValueError):
                read(rows)

    def test_placement_ignores_scout_dispatches(self):
        run = self.runs[0]
        path = self.root / run["trace_dir"] / run["traces"][0]
        sig = ["l2_index_probe", 1, 1, 1, 1, 1, 1]
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Agent_Id", "Queue_Id", "Dispatch_Id", "Kernel_Name", *DIMS,
                        "Start_Timestamp", "End_Timestamp"])
            for i in range(96):
                w.writerow([1, 1, i, "l2_index_scout", *sig[1:], i*10, i*10 + 5])
            w.writerow([1, 1, 96, "bench_warmer_kernel", *sig[1:], 960, 999])
            w.writerow([1, 1, 97, *sig, 1000, 1234])
        self.assertEqual(read_dispatches(self.root, run, [sig], "l2_index_placement"), ([234], True))

    def test_sequential_scan_measures_only_the_final_read(self):
        run = self.runs[0]
        path = self.root / run["trace_dir"] / run["traces"][0]
        sig = ["sequential_scan_read", 1, 1, 1, 1, 1, 1]
        for state, setup in [("after_h2d", []), ("after_read", [sig[0]]),
                             ("after_read_h2d_a", [sig[0], "__amd_rocclr_copyBuffer"]),
                             ("after_read_h2d_b", [sig[0]]),
                             ("after_read_write", [sig[0], "sequential_scan_write"]),
                             ("after_read_write_b", [sig[0], "sequential_scan_write"])]:
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Agent_Id", "Queue_Id", "Dispatch_Id", "Kernel_Name", *DIMS,
                            "Start_Timestamp", "End_Timestamp"])
                for i, name in enumerate(setup + [sig[0]], 1):
                    w.writerow([1, 1, i, name, *sig[1:], i * 10, i * 10 + i])
            self.assertEqual(read_dispatches(self.root, run, [sig], "sequential_memory_scan",
                                             {"condition": state}), ([len(setup)+1], False))
        with self.assertRaisesRegex(ValueError, "signature mismatch"):
            read_dispatches(self.root, run, [sig], "sequential_memory_scan", {"condition":"after_read"})

    def test_warmup_conflict_rejects_only_affected_case(self):
        with gzip.open(self.template, "rt") as f:
            template = json.load(f)
        s = template["series"][0]
        inconsistent = dict(s["cases"][0], case=999, clock_warmup="none")
        s["cases"].append(inconsistent)
        self.template.write_bytes(gzip.compress(json.dumps(template).encode()))
        data = export(self.root, [self.template])
        self.assertEqual([c["case"] for c in data["series"][0]["cases"]], [377])
        self.assertEqual(data["series"][0]["cases"][0]["vector_add_warmup"], True)
        self.assertEqual(data["rejected_cases"][0]["template_case"], 999)
        self.assertIn("warmup", data["rejected_cases"][0]["reason"])

    def test_known_template_encodings(self):
        for label in ("bytes", "cache_lines"):
            self.assertEqual(key("strided_store", "n", 8, dict(sweep=label)),
                             key("strided_write", "n", 8, {}))
        self.assertEqual(key("memory_bandwidth", "n", 8, dict(use_pinned_memory=True)),
                         key("memory_bandwidth", "n", 8, dict(use_pinned_memory="true")))
        self.assertEqual(key("xcd_line_handoff", "n", 8, {}),
                         key("xcd_line_handoff", "n", 8, dict(consumer_op="read")))
        self.assertNotEqual(key("xcd_line_handoff", "n", 8, {}),
                            key("xcd_line_handoff", "n", 8, dict(consumer_op="read_write")))

    def test_partial_is_not_a_complete_median(self):
        (self.root / "runs.jsonl").write_text(json.dumps(self.runs[0])+"\n")
        with self.assertRaisesRegex(ValueError, "no complete"):
            export(self.root, [self.template])


if __name__ == "__main__":
    unittest.main()
