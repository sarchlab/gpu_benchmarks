"""Run the H100 timing selectors against a temporary mixed-protocol DB."""
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import report
import run_all
import simulation_run
import trace_collect as tc


class TimingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "timing.db")
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE runs (id INTEGER PRIMARY KEY, session_id, tier, suite, benchmark,
                scaling_param_name, scaling_param_value, non_scaling_params_json, repetition,
                status, error_message, total_time_ms, started_at, finished_at, profiler,
                total_cycles, clock_lock_mhz);
            CREATE TABLE kernel_results (run_id, kernel_name);
            CREATE TABLE platforms (id);
            CREATE TABLE traces (trace_id TEXT PRIMARY KEY, tier, benchmark, scaling_value,
                non_scaling_params_json, status);
        """)
        args = SimpleNamespace(repo=tmp.name, guidance_db=self.path, timeout=1, tiers="1",
                               benchmarks=[], all_params=True, vector_add_warmup=None)
        self.col = tc.Collector(args, tmp.name, "demo")
        self.addCleanup(self.col.log_f.close)
        self.col.repo = report.REPO
        stderr = patch.object(sys, "stderr", io.StringIO())
        self.err = stderr.start()
        self.addCleanup(stderr.stop)

    def add(self, mode, ms, size="1", block=64, profiler="event"):
        ns = {"block_size": block}
        if mode is not None:
            ns["vector_add_warmup"] = mode
        c = tc.Config(1, "empty_kernel", "num_blocks", size, ns)
        self.db.execute("""
            INSERT INTO runs (tier, benchmark, scaling_param_name, scaling_param_value,
                non_scaling_params_json, total_time_ms, profiler, status)
            VALUES (1, 'empty_kernel', 'num_blocks', ?, ?, ?, ?, 'ok')
        """, (size, json.dumps(ns), ms, profiler))
        self.db.execute("INSERT OR IGNORE INTO traces VALUES (?, 1, 'empty_kernel', ?, ?, 'ok')",
                        (c.trace_id, size, c.ns_json))
        self.db.commit()
        return c.trace_id

    def test_mixed_modes_and_profiler_views(self):
        tid = self.add("true", 90)
        self.assertEqual(self.add("false", 1), tid)
        self.assertEqual(self.add(None, 99), tid)
        self.add("true", 80, profiler="ncu")
        self.add("false", 2, block=256)
        self.add("true", 4, size="8")
        untagged = self.add(None, 7, size="64")
        gt, runs, _, _ = report.load_gt(self.path, "event")
        self.assertIn("--vector-add-warmup true", self.err.getvalue())
        self.assertEqual(gt[tid]["times"], [1])
        self.assertEqual(gt[untagged]["times"], [7])
        self.assertEqual(len(runs), 3)
        self.assertFalse(report.load_gt(self.path, "ncu")[0])
        warmed = tc.TimingFilter(self.path, "true")
        self.assertEqual(report.load_gt(self.path, "event", warmed)[0][tid]["times"], [90])
        self.assertEqual(report.load_gt(self.path, "ncu", warmed)[0][tid]["times"], [80])
        demo, = self.col.demo_configs(self.col.configs())
        self.assertEqual(demo.trace_id, tid)
        self.assertEqual(self.col.gpubench_args(demo)[-4:], ["--vector-add-warmup", "false",
                                                            "--param", "block_size=64"])
        with patch.object(run_all, "GT_DB", self.path):
            self.assertNotIn(("empty_kernel", "8"), run_all.measured())
            self.assertIn(("empty_kernel", "8"), run_all.measured("true"))
        for mode, sizes in [(None, {"1", "64"}), ("true", {"1", "8", "64"})]:
            usable, _ = simulation_run.select_usable(self.path, self.path, mode)
            self.assertEqual(usable[1, "empty_kernel"]['{"block_size":64}'], sizes)

    def test_legacy_and_untagged(self):
        self.add("true", 11, block=32)
        self.add(None, 2, size="8")
        warm, untagged = self.col.configs()
        self.assertEqual(self.col.gpubench_args(warm)[-4:-2], ["--vector-add-warmup", "true"])
        self.assertNotIn("--vector-add-warmup", self.col.gpubench_args(untagged))
        self.assertEqual(report.load_gt(self.path)[0][warm.trace_id]["median_ms"], 11)
        self.col.a.all_params = False
        self.assertEqual([c.trace_id for c in self.col.configs()], [warm.trace_id])
        self.col.a.all_params = True
        self.col.a.vector_add_warmup = "false"
        self.assertEqual([c.trace_id for c in self.col.configs()], [untagged.trace_id])

    def test_pipeline(self):
        for step in ("profile", "tensor", "trace", "report"):
            self.assertEqual(run_all.commands(step)[-2:], ["--vector-add-warmup", "false"])
            self.assertEqual(run_all.commands(step, "true")[-2:], ["--vector-add-warmup", "true"])


if __name__ == "__main__":
    unittest.main()
