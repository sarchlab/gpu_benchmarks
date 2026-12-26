#!/usr/bin/env python3
"""Check dispatch pairing and signed inter-launch gaps."""
import csv
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from clock_fixture import clocked

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_empty_kernel_relaunch import main, BENCH, DIMS, checksum, dispatches, case_env, sequence_cases, stored_sample, verify_headers


class TraceTest(unittest.TestCase):
    case = dict(num_blocks=2, block_size=256, launch_count=2, sync_mode="end")

    def row(self, name, dispatch, start, end, queue=7):
        return dict(Kernel_Name=name, Dispatch_Id=dispatch, Agent_Id=0,
                    Queue_Id=queue, Start_Timestamp=start, End_Timestamp=end,
                    **dict(zip(DIMS, [512, 1, 1, 256, 1, 1])))

    def parse(self, rows, case=None, warmup=True):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel_trace.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, rows[0])
                writer.writeheader()
                writer.writerows(rows)
            return dispatches([path], self.case if case is None else case, 1, warmup)

    def test_no_legacy_donor_for_wave_clock(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", GPUBENCH_TIMER="wave-clock"):
            args = ["relaunch", "--reuse-five", "legacy", "--output", tmp]
            with patch.object(sys, "argv", args), patch("collect_empty_kernel_relaunch.select_gpu") as select:
                with self.assertRaises(SystemExit):
                    main()
                select.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_warmer_must_match_mode(self):
        rows = [self.row("empty_kernel()", i, i*10, i*10+4) for i in (2, 3)]
        self.assertFalse(self.parse(rows, warmup=False)[0]["vector_add_warmup"])
        with self.assertRaises(ValueError):
            self.parse(rows, warmup=True)
        with self.assertRaises(ValueError):
            self.parse([self.row("bench_warmer_kernel()", 1, 5, 19), *rows], warmup=False)
        self.assertEqual(case_env(0, self.case)["BENCH_PARAM_vector_add_warmup"], "false")
        self.assertEqual(case_env(0, self.case, True)["BENCH_PARAM_vector_add_warmup"], "true")

    def test_clocked_dispatches(self):
        rows = [clocked(self.row("empty_kernel()", i, 10, 20), i*40) for i in [2, 1]]
        result = self.parse(rows, warmup=False)
        self.assertEqual([(r["duration_ns"], r["gap_ns"]) for r in result], [(40, None), (80, None)])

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

    def test_sequence_campaign_crosses_both_scopes_with_every_grid_and_mode(self):
        relaunch = json.loads((BENCH / "relaunch_cases.json").read_text())["cases"]
        cases = sequence_cases(relaunch, ("agent", "system"))
        self.assertEqual(len(cases), 1632)
        self.assertFalse(any("launch_count" in case for case in cases))
        self.assertCountEqual(
            [(c["num_blocks"], c["block_size"], c["sync_mode"], c["launch_sequence"], c["fence_scope"])
             for c in cases],
            itertools.product(sorted({c["num_blocks"] for c in relaunch}),
                              sorted({c["block_size"] for c in relaunch}),
                              ["each", "end"], ["AAA", "ABA", "BAA"], ["agent", "system"]),
        )

    def test_hip_scope_is_set_before_launch_and_verified_by_packet_header(self):
        case = dict(num_blocks=1, block_size=64, sync_mode="end", launch_sequence="ABA")
        for scope, setting, header in (("agent", "1", 0x0B02), ("system", "0", 0x1502)):
            self.assertEqual(case_env(0, dict(case, fence_scope=scope))["AMD_OPT_FLUSH"], setting)
            log = f"Dispatch Header = 0x1502\nBarrierValue Header = 0x1500\n" + (f"Dispatch Header = {header:#x}\n" * 3)
            self.assertEqual(verify_headers(log, header), [header] * 3)
            with self.assertRaisesRegex(ValueError, "unexpected HIP target"):
                verify_headers(log, 0x1502 if scope == "agent" else 0x0B02)
        self.assertNotIn("AMD_OPT_FLUSH", case_env(0, case))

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
            with self.assertRaisesRegex(ValueError, "unexpected vector-add warmer"):
                stored_sample(directory, directory, case, 1)
            result, receipt = stored_sample(directory, directory, case, 1, warmup=True)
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
