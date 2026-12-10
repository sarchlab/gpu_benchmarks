#!/usr/bin/env python3
"""Check dispatch pairing and signed inter-launch gaps."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_empty_kernel_relaunch import DIMS, dispatches


class TraceTest(unittest.TestCase):
    case = dict(num_blocks=2, block_size=256, launch_count=2, sync_mode="end")

    def row(self, name, dispatch, start, end, queue=7):
        return dict(Kernel_Name=name, Dispatch_Id=dispatch, Agent_Id=0,
                    Queue_Id=queue, Start_Timestamp=start, End_Timestamp=end,
                    **dict(zip(DIMS, [512, 1, 1, 256, 1, 1])))

    def parse(self, rows):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel_trace.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, rows[0])
                writer.writeheader()
                writer.writerows(rows)
            return dispatches([path], self.case, 1)

    def test_dispatch_id_order_and_negative_gap(self):
        samples = self.parse([
            self.row("bench_warmer_kernel(float*)", 1, 5, 19),
            self.row("empty_kernel()", 3, 23, 27),
            self.row("empty_kernel()", 2, 20, 24),
        ])
        self.assertEqual([s["dispatch_id"] for s in samples], [2, 3])
        self.assertEqual([s["duration_ns"] for s in samples], [4, 4])
        self.assertEqual([s["gap_ns"] for s in samples], [None, -1])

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


if __name__ == "__main__":
    unittest.main()
