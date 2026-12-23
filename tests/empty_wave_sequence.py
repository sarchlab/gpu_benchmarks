"""Exercise the single-wave ISA and trace checks without a GPU."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

from empty_wave_sequence_isa import check_entry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from collect_empty_kernel_relaunch import DIMS
from empty_wave_sequence_trace import samples


class EmptyWaveTest(unittest.TestCase):
    def test_entry_must_terminate_immediately(self):
        header = "0000000000001d00 <empty_wave>:\n"
        end = "    s_endpgm       // 000000001D00: BF810000\n"
        check_entry(header + end + "    s_code_end     // 000000001D04: BF9F0000\n")
        with self.assertRaises(ValueError):
            check_entry(header + "    s_nop 0         // 000000001D00: BF800000\n" +
                        end.replace("1D00", "1D04"))
        with self.assertRaises(ValueError):
            check_entry(header + end.replace("1D00", "1D04"))

    def test_manifest_selects_two_long_sequences(self):
        manifest = json.loads((ROOT / "tier1/empty_wave_sequence/hip/params.json").read_text())
        self.assertEqual(manifest["platforms"], ["rocm"])
        self.assertEqual(manifest["kernels"], ["empty_wave"])
        self.assertEqual(manifest["scaling_param"]["values"], [16384])
        params = {p["name"]: p for p in manifest["non_scaling_params"]}
        self.assertEqual(params["sync_mode"]["values"], ["each", "end"])
        self.assertEqual(params["vector_add_warmup"]["default"], "true")

    @staticmethod
    def row(name, dispatch, start, end):
        return dict(Kernel_Name=name, Dispatch_Id=dispatch, Agent_Id=0, Queue_Id=7,
                    Start_Timestamp=start, End_Timestamp=end,
                    **dict(zip(DIMS, [64, 1, 1, 64, 1, 1])))

    def parse(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            with (Path(tmp) / "1_kernel_trace.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, rows[0])
                writer.writeheader()
                writer.writerows(rows)
            return samples(Path(tmp), 2, "end", 3)

    def test_only_setup_may_precede_an_uninterrupted_sequence(self):
        rows = [self.row("fill", 1, 1, 2),
                self.row("bench_warmer_kernel(float*)", 2, 2, 12),
                self.row("empty_wave", 5, 21, 25),
                self.row("empty_wave", 3, 19, 22)]
        result = self.parse(rows)
        self.assertEqual([r["launch"] for r in result], [1, 2])
        self.assertEqual([r["duration_ns"] for r in result], [3, 4])
        self.assertEqual([r["gap_ns"] for r in result], [None, -1])
        with self.assertRaisesRegex(ValueError, "unexpected dispatch"):
            self.parse(rows + [self.row("empty_kernel", 4, 20, 21)])
        with self.assertRaisesRegex(ValueError, "expected 2"):
            self.parse(rows[:-1])
        with self.assertRaisesRegex(ValueError, "warmer"):
            self.parse(rows[2:])
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.parse(rows[:-1] + [dict(rows[-1], Workgroup_Size_X=32)])


if __name__ == "__main__":
    unittest.main()
