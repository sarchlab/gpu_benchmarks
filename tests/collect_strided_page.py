"""GPU-free page sweep coverage and trace validation."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_strided_page import DIMS, KERNELS, PAGE, params, plan, read_sample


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

    def test_target(self):
        case = list(plan())[137]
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

            def parse(rows):
                with (root / "trace_kernel_trace.csv").open("w") as f:
                    writer = csv.DictWriter(f, fieldnames=list(target))
                    writer.writeheader()
                    writer.writerows(rows)
                return read_sample(root, case)

            self.assertEqual(parse([warmer, target])["start_ns"], 100)
            for bad in ([target], [warmer, target, target], [dict(warmer, Agent_Id=1), target],
                        [dict(warmer, End_Timestamp=101), target], [warmer, dict(target, Grid_Size_X=threads)]):
                with self.assertRaises(ValueError):
                    parse(bad)


if __name__ == "__main__":
    unittest.main()
