import csv
import io
import unittest

from summarize import summarize

HEADER = ("rep,stride_bytes,competitors,b_offset_bytes,lag_ticks,dirty,reread,"
          "calibration,evict_issue,probe_issue,producer_done,b_issue,b_done\n")


def analyze(rows, mode):
    data = io.StringIO(HEADER + "\n".join(",".join(map(str, row)) for row in rows))
    out = io.StringIO()
    summarize(data, mode, out)
    return list(csv.DictReader(io.StringIO(out.getvalue())))


class SummaryTest(unittest.TestCase):
    def test_interaction(self):
        rows = [[0, 65536, 8, 256, 0, dirty, reread, 0, 10, 20, 100, 30,
                 50 + 4 * dirty + 6 * reread + 17 * dirty * reread]
                for dirty in (0, 1) for reread in (0, 1)]
        result, = analyze(rows, "interference")
        for arm, expected in zip(("clean_control", "clean_reread", "dirty_control", "dirty_reread"),
                                 (20, 26, 24, 47)):
            self.assertEqual(result[f"{arm}_B_ticks"], str(expected))
        self.assertEqual(result["median_interaction_ticks"], "17")
        self.assertEqual(result["dirty_reread_overlap_fraction"], "1.0")
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                analyze(bad, "interference")

    def test_ragged_row(self):
        for row in ([0] * 12, [0] * 14):
            with self.assertRaisesRegex(ValueError, "wrong number of fields on line 2"):
                analyze([row], "interference")

    def test_eviction(self):
        rows = [[0, 65536, 8, 256, 0, 0, 1, c, 10, 20, 40 + 10 * c, 0, 0]
                for c in (1, 2)]
        result, = analyze(rows, "eviction")
        self.assertEqual(result["paired_difference_ticks"], "10")


if __name__ == "__main__":
    unittest.main()
