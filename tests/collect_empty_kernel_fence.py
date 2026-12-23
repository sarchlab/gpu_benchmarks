#!/usr/bin/env python3
"""Validate the raw AQL dispatch packet proof without a GPU."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from collect_empty_kernel_fence import packets, read_sample
from collect_empty_kernel_relaunch import DIMS


HEADERS = {"none": 1282, "agent": 3330, "system": 5378}


class PacketValidation(unittest.TestCase):
    def check_packets(self, records, scope):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "command.log"
            path.write_text("warmup complete\n" + "\n".join(
                json.dumps(record, separators=(",", ":")) for record in records
            ))
            return packets(path, scope, 3)

    def records(self, scope):
        return [dict(type="aql_packet", launch=i + 1, queue_index=i + 5,
                     header=HEADERS[scope], setup=1, release_fence=scope)
                for i in range(3)]

    def test_trace_matches_requested_warmup(self):
        case = dict(num_blocks=1, block_size=64, sync_mode="each", launch_count=3, release_fence="agent")
        for warmup in (False, True):
            with self.subTest(warmup=warmup), tempfile.TemporaryDirectory() as folder:
                path = Path(folder)
                (path / "command.log").write_text("\n".join(
                    json.dumps(r, separators=(",", ":")) for r in self.records("agent")))
                with (path / "kernel_trace.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["Kernel_Name", "Agent_Id", "Queue_Id", "Dispatch_Id",
                                     "Start_Timestamp", "End_Timestamp", *DIMS])
                    names = (["bench_warmer_kernel"] if warmup else []) + ["empty_kernel"] * 3
                    for i, name in enumerate(names):
                        writer.writerow([name, 0, 1, i, i*10, i*10+5, 64, 1, 1, 64, 1, 1])
                samples = read_sample(path, case, 1, warmup)
                self.assertEqual([r["vector_add_warmup"] for r in samples], [warmup]*3)
                with self.assertRaisesRegex(ValueError, "vector-add warmer"):
                    read_sample(path, case, 1, not warmup)

    def test_all_supported_release_scopes(self):
        for scope in HEADERS:
            with self.subTest(scope=scope):
                records = self.records(scope)
                self.assertEqual(self.check_packets(records, scope), records)

    def test_other_fields_or_wrong_release_are_rejected(self):
        for override in ({"header": HEADERS["none"]}, {"header": 3330 ^ 256},
                         {"header": 3330 ^ 1024}, {"setup": 2}, {"release_fence": "system"}):
            with self.subTest(override=override):
                records = self.records("agent")
                records[1].update(override)
                with self.assertRaisesRegex(ValueError, "unexpected"):
                    self.check_packets(records, "agent")

    def test_missing_or_unordered_packets_are_rejected(self):
        records = self.records("system")
        for bad in (records[:2], records[::-1], [records[0], records[1],
                    dict(records[2], queue_index=8)]):
            with self.assertRaisesRegex(ValueError, "incomplete or unordered"):
                self.check_packets(bad, "system")


if __name__ == "__main__":
    unittest.main()
