#!/usr/bin/env python3
"""A group—not an individual load/store—is the denominator of the fitted slope."""
import importlib.util
import itertools
import json
import sqlite3
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("fit", Path(__file__).resolve().parents[1] /
                                              "scripts/analyze_grouped_memory_access.py")
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)


class AnalysisTest(unittest.TestCase):
    def test_fit_axes_and_kernel_names_match_runner_manifest(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "tier1/grouped_memory_access/hip/params.json").read_text())
        self.assertEqual(manifest["scaling_param"]["name"], "num_groups")
        self.assertEqual(manifest["scaling_param"]["values"], list(fit.LENGTHS))
        axes = {p["name"]: p["values"] for p in manifest["non_scaling_params"]
                if p["name"] != "vector_add_warmup"}
        self.assertEqual(axes, {"operation": list(fit.OPERATIONS),
                                "ops_per_group": list(fit.WIDTHS),
                                "instruction_stride_bytes": list(fit.INSTRUCTION_STRIDES),
                                "group_stride_bytes": list(fit.GROUP_STRIDES)})
        self.assertCountEqual(manifest["kernels"], [f"vmem_{op}_k{k}"
                              for op in fit.OPERATIONS for k in fit.WIDTHS])

    def test_database_sample_units_and_rejections(self):
        root = Path(__file__).resolve().parents[1]
        with sqlite3.connect(":memory:") as db:
            db.executescript((root / "docs/schema.sql").read_text())
            db.execute("INSERT INTO platforms (hostname, os, gpu_model, platform_type) "
                       "VALUES ('test', 'linux', 'MI300X', 'rocm')")
            db.execute("INSERT INTO sessions (platform_id, repetitions) VALUES (1, 7)")
            config = {"operation": "load", "group_stride_bytes": 8192, "instruction_stride_bytes": 16, "ops_per_group": 8}
            db.execute("INSERT INTO runs (session_id, tier, suite, benchmark, scaling_param_name, "
                       "scaling_param_value, non_scaling_params_json, repetition) "
                       "VALUES (1, 1, 'microbench', 'grouped_memory_access', 'num_groups', '64', ?, 1)",
                       (json.dumps(config),))
            db.execute("INSERT INTO kernel_results (run_id, kernel_name, time_ms) "
                       "VALUES (1, 'vmem_load_k8', 0.25)")
            samples, repetitions = fit.read_samples(db, 1)
            self.assertEqual(repetitions, 7)
            self.assertEqual(samples, {("load", 8192, 16, 8, 64, 1): 250000})
            db.execute("UPDATE runs SET benchmark='vmem_group'")
            self.assertEqual(fit.read_samples(db, 1), (samples, repetitions))
            db.execute("UPDATE kernel_results SET kernel_name='vmem_store_k8'")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                fit.read_samples(db, 1)

    def test_slopes_and_repetition_spread(self):
        samples = {(op, group, inner, k, n, rep): 3000 + (k+2)*n + 5*rep
                   for op, group, inner, k, n, rep in itertools.product(
                       ("load", "store"), fit.GROUP_STRIDES, fit.INSTRUCTION_STRIDES,
                       fit.WIDTHS,
                       fit.LENGTHS, range(1, 4))}
        points, curves = fit.fits(samples, 3)
        self.assertEqual(len(points), 1440)
        self.assertEqual(len(curves), 360)
        for _, _, _, k, slope, intercept, a, b, c in curves:
            self.assertEqual((slope, a, b, c), (k+2,)*4)
            self.assertEqual(intercept, 3010)
        self.assertEqual(points[-1][-1] - points[-1][-3], 10)
        samples.popitem()
        with self.assertRaisesRegex(ValueError, "missing"):
            fit.fits(samples, 3)


if __name__ == "__main__":
    unittest.main()
