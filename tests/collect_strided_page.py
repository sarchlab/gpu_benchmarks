"""GPU-free page and tile sweep coverage and trace validation."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from clock_fixture import clocked
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_strided_page import DIMS, KERNELS, PAGE, params, plan, read_sample, tile_plan


class PageTest(unittest.TestCase):
    def test_manifest(self):
        cases = list(plan())
        self.assertEqual(Counter(c["benchmark"] for c in cases), {"strided_read": 138, "strided_write": 126})
        self.assertEqual(len({(c["benchmark"], *params(c).values()) for c in cases}), 264)
        for case in cases:
            s, w = case["lane_stride_bytes"], case["num_waves"]
            pitch = (63 * s // 128 + 1) * 128
            offsets = [i * pitch + j * s for i in range(w) for j in range(64)]
            self.assertLess(max(offsets), 256 << 20)
            self.assertEqual(case["pages_2mib"], len({o // PAGE for o in offsets}))
            self.assertEqual(len(set(offsets)), 64 * w)
            if case["num_blocks"] > 1:
                self.assertEqual((case["benchmark"], s, w, case["cache_policy"]),
                                 ("strided_read", 524288, 4, "T"))
        self.assertEqual({c["num_blocks"] for c in cases}, {1, 8, 16, 32, 64, 128, 304})
        self.assertEqual({c["pages_2mib"] for c in cases if c["cache_policy"] == "NT"}, {127})

    def test_tile_manifest(self):
        cases = list(tile_plan())
        self.assertEqual(Counter(c["benchmark"] for c in cases), {"strided_read": 496, "strided_write": 496})
        self.assertEqual(len({(c["benchmark"], *params(c).values()) for c in cases}), 992)
        counts = Counter()
        for c in cases:
            self.assertEqual((c["sweep"], c["num_blocks"], c["cache_policy"]), ("tile", 1, "T"))
            self.assertNotIn("lane_stride_bytes", params(c))
            self.assertIn(c["rounds"], (1, 8, 64, 512))
            self.assertIn(c["tile_width"], (2, 4, 8, 16))
            self.assertIn(c["row_stride_bytes"], (256, 384, 448, 512, 576, 1024))
            self.assertIn(c["num_waves"], (1, 4, 16))
            self.assertIn(c["wave_layout"], ("shared",) if c["num_waves"] == 1 else ("shared", "private"))
            counts[c["lane_order"]] += 1
            if c["lane_order"] == "interleave":
                self.assertIn(dict(c, lane_order="linear"), cases)
                self.assertEqual((c["tile_width"], c["wave_layout"]), (8, "shared"))
                self.assertIn(c["row_stride_bytes"], (448, 512))
                self.assertIn(c["num_waves"], (1, 16))
        self.assertEqual(counts, {"linear": 960, "interleave": 32})

    def test_target(self):
        for case in (list(plan())[137], list(tile_plan())[0], list(tile_plan())[-1]):
            with self.subTest(case=case):
                self.check_target(case)

    def check_target(self, case):
        symbol = KERNELS[case["benchmark"]]
        params_out = dict(params(case), verification="full_cpu_v1")
        threads = case["num_waves"] * 64
        geometry = [threads * case["num_blocks"], 1, 1, threads, 1, 1]
        target = dict(Kernel_Name=symbol, Agent_Id=0, Start_Timestamp=100, End_Timestamp=120,
                      **dict(zip(DIMS, geometry)))
        warmer = dict(target, Kernel_Name="bench_warmer_kernel(float*)", Start_Timestamp=1, End_Timestamp=99)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "command.log").write_text(json.dumps(dict(type="kernel", name=symbol, params=params_out),
                                                          separators=(",", ":")) + "\n")

            def parse(rows, warmup=True):
                with (root / "trace_kernel_trace.csv").open("w") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                return read_sample(root, case, warmup)

            self.assertEqual(parse([clocked(dict(target, Dispatch_Id=1))], False)["duration_ns"], 100)
            self.assertEqual(parse([warmer, target])["start_ns"], 100)
            self.assertFalse(parse([target], warmup=False)["vector_add_warmup"])
            with self.assertRaises(ValueError):
                parse([warmer, target], warmup=False)
            for bad in ([target], [warmer, target, target], [dict(warmer, Agent_Id=1), target],
                        [dict(warmer, End_Timestamp=101), target], [warmer, dict(target, Grid_Size_X=threads - 1)]):
                with self.assertRaises(ValueError):
                    parse(bad)


if __name__ == "__main__":
    unittest.main()
