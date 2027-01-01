"""Compare the actual offline dispatch plans with the reviewed MI300X selection."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "gpubench"


def identity(name, params):
    # The same measurement may appear on the byte and cache-line panels.
    params = dict(params)
    params.pop("vector_add_warmup", None)
    if params.get("sweep") == "cache_lines":
        del params["sweep"]
    return json.dumps([name, params], sort_keys=True, separators=(",", ":"))


def plan(*args):
    raw = subprocess.check_output([BINARY, "collect-dispatches", "--calibration", "--plan", *args], cwd=ROOT)
    return json.loads(raw)


def dedicated(script, *args):
    raw = subprocess.check_output([sys.executable, ROOT / "scripts" / script, *args], cwd=ROOT)
    rows = json.loads(raw) if "manifest" in args else map(json.loads, raw.splitlines())
    return [identity(row["benchmark"], row["params"]) for row in rows]


class Selection(unittest.TestCase):
    def configurations(self, *args):
        rows = plan(*args)
        keys = {}
        for i, row in enumerate(rows, 1):
            self.assertEqual(row["case"], i)
            self.assertEqual(row["parameters"]["vector_add_warmup"], "false")
            params = {**row["parameters"], row["axis"]: row["x"]}
            key = identity(row["benchmark"], params)
            self.assertNotIn(key, keys)
            keys[key] = row["benchmark"]
        return keys

    def test_compact_plan(self):
        normal = self.configurations()
        compact = self.configurations("--mi300x-compact")
        full = self.configurations("--include-cache-lines")
        extended = self.configurations("--mi300x-compact", "--include-cache-lines")
        self.assertLess(normal.keys(), full.keys())
        self.assertLess(extended.keys(), full.keys())
        self.assertEqual(compact.keys(), normal.keys() & extended.keys())
        self.assertEqual(len(normal) - len(compact), 6248)
        self.assertEqual(len(full) - len(normal), 20000)
        self.assertEqual(len(extended) - len(compact), 8237)
        removed = full.keys() - extended.keys()
        self.assertEqual(len(removed), 18011)
        # From the two v5.8.0 audit lists without Memory Level Bandwidth, plus the
        # shortened Mixbench and CUTCP sweeps. Independent of case numbers and
        # ordering.
        fingerprint = hashlib.sha256("\n".join(sorted(removed)).encode()).hexdigest()
        self.assertEqual(fingerprint, "96e34e8b8475558d1993d77a789fc9a586c6d3d926b5ff9725b8a2ea427d0631")
        counts = Counter(extended.values())
        self.assertEqual(counts["strided_read"], 13045)
        self.assertEqual(counts["strided_write"], 9710)
        self.assertEqual(counts["memory_level_bandwidth"], 240)
        self.assertEqual(counts["shared_mem_bandwidth"], 64)
        self.assertEqual(counts["mixbench"], 60)
        self.assertEqual(counts["parboil_cutcp"], 16)

    def test_shortened_sweeps(self):
        for name, axis, kept in (
            ("mixbench", "buffer_size_mb", {"buffer_size_mb": {1, 8, 64}}),
            ("parboil_cutcp", "num_atoms", {"num_atoms": {5000, 20000}, "cutoff_radius": {8, 12}}),
        ):
            def chosen(row):
                values = {**row["parameters"], axis: row["x"]}
                return all(float(values[key]) in allowed for key, allowed in kept.items())
            rows = plan("--benchmark", name)
            compact = plan("--benchmark", name, "--mi300x-compact")
            self.assertEqual([(r["x"], r["parameters"]) for r in compact],
                             [(r["x"], r["parameters"]) for r in rows if chosen(r)])

    def test_full_cu_endpoint(self):
        for args in ([], ["--mi300x-compact"]):
            with patch.dict("os.environ", GPUBENCH_ARCH="gfx942"):
                expected = plan("--benchmark", "memory_level_bandwidth", *args)
            self.assertEqual(len(expected), 240)
            # The bandwidth is the slope over passes, so both counts must stay.
            self.assertEqual({r["x"] for r in expected}, {1, 4})
            self.assertEqual({r["parameters"]["working_set_mib"] for r in expected}, {8, 128, 320})
            affected = [r for r in expected if r["parameters"]["workgroups"] == 304]
            self.assertTrue(affected)
            for row in affected:
                row["parameters"]["workgroups"] = 256
            with patch.dict("os.environ", GPUBENCH_ARCH="gfx950"):
                self.assertEqual(plan("--benchmark", "memory_level_bandwidth", *args), expected)
                last = affected[-1]
                subset = plan("--benchmark", "memory_level_bandwidth", *args,
                              "--case-ids", str(last["case"]))
                self.assertEqual(subset, [dict(last, case=1, source_case=last["case"])])

    def test_empty_streams(self):
        args = ("--benchmark", "empty_kernel")
        with patch.dict("os.environ", GPUBENCH_ARCH="gfx950", GPUBENCH_TIMER="wave-clock"):
            original = plan(*args)
            self.assertEqual(len(original), 187)
            self.assertTrue(all("stream_index" not in c["parameters"] for c in original))
        with patch.dict("os.environ", GPUBENCH_ARCH="gfx942", GPUBENCH_TIMER="rocprofv3"):
            self.assertEqual(plan(*args), original)
        expected = [dict(c, case=2*i+j, parameters=dict(c["parameters"], stream_index=index))
                    for i, c in enumerate(original) for j, index in enumerate((2, 4), 1)]
        for arch in ("gfx942", ""):
            with patch.dict("os.environ", GPUBENCH_ARCH=arch, GPUBENCH_TIMER="wave-clock"):
                self.assertEqual(plan(*args), expected)
                self.assertEqual(plan(*args, "--mi300x-compact"), expected)
                self.assertEqual(plan(*args, "--case-ids", "2,373"),
                                 [dict(expected[j-1], source_case=j, case=i)
                                  for i, j in enumerate((2, 373), 1)])
                with self.assertRaises(subprocess.CalledProcessError):
                    plan(*args, "--vector-add-warmup", "true")

    def test_warmed_suite_skips_only_fixed_stream_empty_kernel(self):
        command = [BINARY, "collect-dispatches", "--calibration", "--plan", "--vector-add-warmup", "true"]
        with patch.dict("os.environ", GPUBENCH_ARCH="gfx942", GPUBENCH_TIMER="wave-clock"):
            for flags in (("--mi300x-compact",), ("--tier", "1"), ("--tier", "2")):
                original = plan(*flags)
                expected = [row for row in original if row["benchmark"] != "empty_kernel"]
                for i, row in enumerate(expected, 1):
                    row["case"] = i
                    row["parameters"]["vector_add_warmup"] = "true"
                result = subprocess.run([*command, *flags], capture_output=True, check=True, cwd=ROOT)
                self.assertEqual(b"Skipping empty_kernel" in result.stderr, len(expected) < len(original))
                self.assertEqual(json.loads(result.stdout), expected)
        for arch, timer in (("gfx950", "wave-clock"), ("gfx942", "rocprofv3")):
            with patch.dict("os.environ", GPUBENCH_ARCH=arch, GPUBENCH_TIMER=timer):
                rows = plan("--benchmark", "empty_kernel", "--vector-add-warmup", "true")
                self.assertEqual(len(rows), 187)
                self.assertTrue(all(r["parameters"]["vector_add_warmup"] == "true" for r in rows))

    def test_instruction_fetch_layout(self):
        name = "instruction_fetch_layout"
        expected = {(shift, groups) for shift in (0, 64, 128, 256, 508, 512, 516, 768)
                    for groups in (1, 16)}
        with patch.dict("os.environ", GPUBENCH_ARCH="gfx942", GPUBENCH_TIMER="wave-clock"):
            rows = plan("--benchmark", name)
            self.assertEqual(plan("--benchmark", name, "--mi300x-compact"), rows)
            self.assertEqual(len(rows), len(expected))
            for i, row in enumerate(rows, 1):
                self.assertEqual(row["case"], i)
                self.assertEqual(row["axis"], "shift_bytes")
                params = row["parameters"].copy()
                expected.remove((row["x"], params.pop("workgroups")))
                self.assertEqual(params, dict(waves_per_group=4, launch_count=2,
                                              vector_add_warmup="false"))
        with patch.dict("os.environ", GPUBENCH_ARCH="gfx950"):
            self.assertFalse(any(row["benchmark"] == name for row in plan("--tier", "1")))

    def test_store_ack_latency(self):
        name = "store_ack_latency"
        expected = {(k, w, offset) for k in (1, 2, 4, 8, 16, 32, 64)
                    for w in range(1, 8) for offset in (0, 2048)}
        with patch.dict("os.environ", GPUBENCH_ARCH="gfx942", GPUBENCH_TIMER="wave-clock"):
            rows = plan("--benchmark", name)
            self.assertEqual(plan("--benchmark", name, "--mi300x-compact"), rows)
            self.assertEqual(len(rows), len(expected))
            for i, row in enumerate(rows, 1):
                self.assertEqual(row["case"], i)
                self.assertEqual(row["axis"], "burst")
                params = row["parameters"].copy()
                expected.remove((row["x"], params.pop("waves"), params.pop("offset_bytes")))
                self.assertEqual(params, dict(workgroups=1, kib_per_wave=512, sweeps=64,
                                              vector_add_warmup="false"))
        with patch.dict("os.environ", GPUBENCH_ARCH="gfx950"):
            self.assertFalse(any(row["benchmark"] == name for row in plan("--tier", "1")))

    def test_dispatch_variants(self):
        variants = ("bare", "unused_args", "same_end", "cp_end", "one_read", "arg_only", "stencil2d_kernel")
        expected = {(name, n) for name in variants for n in (1, 16, 256, 4096)}
        for args in ([], ["--mi300x-compact"]):
            rows = plan("--benchmark", "dispatch_variants", *args)
            self.assertEqual(len(rows), len(expected))
            self.assertEqual({(row["parameters"]["variant"], row["x"]) for row in rows}, expected)
            for row in rows:
                self.assertEqual(row["axis"], "launch_count")
                self.assertEqual(row["parameters"], dict(variant=row["parameters"]["variant"],
                                 block_side=16, grid_side=4, vector_add_warmup="false"))

    def test_single_benchmark_and_controls(self):
        default = plan("--benchmark", "atomic_operations")
        self.assertEqual(len(default), 441)
        for warmup in ("true", "false"):
            rows = plan("--mi300x-compact", "--benchmark", "atomic_operations", "--vector-add-warmup", warmup)
            self.assertEqual(len(rows), 434)
            for row in rows:
                self.assertEqual(row["parameters"]["vector_add_warmup"], warmup)
                self.assertNotEqual((row["x"], row["parameters"]["num_blocks"],
                                     row["parameters"]["address_pattern"]), (512, 4096, "shared"))

    def test_dedicated_collectors_agree(self):
        for full in (True, False):
            flags = ["--full"] if full else []
            generic = self.configurations(*([] if full else ["--mi300x-compact"]))
            for cmd, size in [(("cu_issue_plan.py",), 930 if full else 891),
                              (("gfx942_diagnostics.py", "manifest"), 527 if full else 504)]:
                rows = dedicated(*cmd, *flags)
                self.assertEqual(len(rows), size)
                self.assertEqual(len(set(rows)), size)
                self.assertTrue(set(rows) <= generic.keys())


if __name__ == "__main__":
    unittest.main()
