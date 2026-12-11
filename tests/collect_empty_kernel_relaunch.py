#!/usr/bin/env python3
"""Check dispatch pairing and signed inter-launch gaps."""
import csv
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_empty_kernel_relaunch import BENCH, DIMS, checksum, dispatches, stored_sample


class TraceTest(unittest.TestCase):
    case = dict(num_blocks=2, block_size=256, launch_count=2, sync_mode="end")

    def row(self, name, dispatch, start, end, queue=7):
        return dict(Kernel_Name=name, Dispatch_Id=dispatch, Agent_Id=0,
                    Queue_Id=queue, Start_Timestamp=start, End_Timestamp=end,
                    **dict(zip(DIMS, [512, 1, 1, 256, 1, 1])))

    def parse(self, rows, case=None):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel_trace.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, rows[0])
                writer.writeheader()
                writer.writerows(rows)
            return dispatches([path], self.case if case is None else case, 1)

    def test_dispatch_id_order_and_negative_gap(self):
        samples = self.parse([
            self.row("bench_warmer_kernel(float*)", 1, 5, 19),
            self.row("empty_kernel()", 3, 23, 27),
            self.row("empty_kernel()", 2, 20, 24),
        ])
        self.assertEqual([s["dispatch_id"] for s in samples], [2, 3])
        self.assertEqual([s["duration_ns"] for s in samples], [4, 4])
        self.assertEqual([s["gap_ns"] for s in samples], [None, -1])

    def test_mixed_sequence_requires_kernel_names_in_dispatch_order(self):
        case = dict(self.case, launch_count=3, launch_sequence="ABA")
        rows = [
            self.row("bench_warmer_kernel()", 1, 5, 19),
            self.row("empty_kernel_b", 3, 25, 29),
            self.row("_Z12empty_kernelv", 2, 20, 24),
            self.row("empty_kernel()", 4, 30, 34),
        ]
        samples = self.parse(rows, case)
        self.assertEqual([s["kernel"] for s in samples],
                         ["empty_kernel", "empty_kernel_b", "empty_kernel"])
        with self.assertRaisesRegex(ValueError, "expected sequence BAA, got ABA"):
            self.parse(rows, dict(case, launch_sequence="BAA"))

    def test_sequence_campaign_includes_fresh_control_in_both_sync_modes(self):
        cases = json.loads((BENCH / "relaunch_cases.json").read_text())["sequence_cases"]
        self.assertCountEqual(
            [(c["num_blocks"], c["block_size"], c["launch_count"], c["sync_mode"], c["launch_sequence"])
             for c in cases],
            itertools.product([1], [64], [3], ["each", "end"], ["AAA", "ABA", "BAA"]),
        )

    def test_reject_split_queue(self):
        with self.assertRaisesRegex(ValueError, "multiple trace files, GPUs or queues"):
            self.parse([
                self.row("bench_warmer_kernel()", 1, 5, 19),
                self.row("empty_kernel()", 2, 20, 24),
                self.row("empty_kernel()", 3, 25, 29, queue=9),
            ])

    def test_reject_warmer_between_dispatches(self):
        with self.assertRaisesRegex(ValueError, "overlaps or follows"):
            self.parse([
                self.row("bench_warmer_kernel()", 1, 5, 19),
                self.row("empty_kernel()", 2, 20, 24),
                self.row("bench_warmer_kernel()", 3, 25, 26),
                self.row("empty_kernel()", 4, 27, 29),
            ])

    def test_retain_three_ordered_points_from_verified_five_launch_trace(self):
        case = dict(self.case, launch_count=3)
        rows = [self.row("bench_warmer_kernel()", 1, 5, 19)]
        rows += [self.row("empty_kernel()", i, i * 10, i * 10 + 4) for i in range(2, 7)]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            trace = directory / "kernel_trace.csv"
            with trace.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, rows[0])
                writer.writeheader()
                writer.writerows(rows)
            (directory / "receipt.json").write_text(json.dumps(
                dict(source="reused_five", measured_launch_count=5,
                     trace_file=trace.name, trace_sha256=checksum(trace))))
            result, receipt = stored_sample(directory, directory, case, 1)
            self.assertEqual([r["dispatch_id"] for r in result], [2, 3, 4])
            self.assertEqual([r["launch_count"] for r in result], [3, 3, 3])
            self.assertEqual(receipt["measured_launch_count"], 5)
            trace.write_text(trace.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "trace differs"):
                stored_sample(directory, directory, case, 1)

    def test_plan_covers_all_retained_grid_and_block_combinations(self):
        cases = json.loads((BENCH / "relaunch_cases.json").read_text())["cases"]
        original = json.loads((BENCH / "params.json").read_text())
        grids = [g for g in original["scaling_param"]["values"] if g <= 262144]
        blocks = original["non_scaling_params"][0]["values"]
        actual = [(c["num_blocks"], c["block_size"], c["launch_count"], c["sync_mode"])
                  for c in cases]
        self.assertEqual(len(actual), 272)
        self.assertCountEqual(actual, itertools.product(grids, blocks, [3], ["each", "end"]))


if __name__ == "__main__":
    unittest.main()
