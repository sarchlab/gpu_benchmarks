#!/usr/bin/env python3
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect_rocm as collector


class ClockTest(unittest.TestCase):
    def exercise(self, fail_set=False, interrupted=False, no_domain=False, restore_readback_error=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pci = "0000:45:00.0"
            (root / pci).mkdir()
            mode = root / pci / "power_dpm_force_performance_level"
            mode.write_text("auto\n")
            values = {"min": 500, "max": 2100}
            readbacks = []
            def smi(command, text):
                self.assertEqual(command[:1], ["amd-smi"])
                self.assertEqual(command[2:4], ["-g", pci])
                if command[1] == "metric":
                    readbacks.append(True)
                    if restore_readback_error and len(readbacks) == 4:
                        raise subprocess.CalledProcessError(1, command)
                    return "".join(f" GFX_{i}:\n  CLK: 740 MHz\n  MIN_CLK: {values['min']} MHz\n"
                                   f"  MAX_CLK: {values['max']} MHz\n" for i in range(7 if no_domain else 8))
                self.assertEqual(command[4:6], ["-L", "sclk"])
                bound, target = command[6:]
                if fail_set and bound == "min" and target == "1680":
                    raise subprocess.CalledProcessError(1, command)
                mode.write_text("manual\n")
                values[bound] = int(target)
                self.assertLessEqual(values["min"], values["max"])
            collected = []
            def collect(tick):
                collected.append(True)
                tick()
                if interrupted:
                    raise KeyboardInterrupt
                return 7
            log = io.StringIO()
            def run():
                return collector.run_clamped(pci, "MI300X", 1680, log, collect, root, smi)
            if fail_set:
                with self.assertRaises(subprocess.CalledProcessError):
                    run()
            elif interrupted:
                with self.assertRaises(KeyboardInterrupt):
                    run()
            elif no_domain:
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    run()
            else:
                self.assertEqual(run(), 7)
            self.assertEqual(values, {"min": 500, "max": 2100})
            self.assertEqual(mode.read_text().strip(), "auto")
            self.assertEqual(bool(collected), not (fail_set or no_domain))
            observations = [json.loads(row) for row in log.getvalue().splitlines()]
            self.assertEqual(observations[-1]["event"], "before" if no_domain else "restored")
            self.assertEqual(observations[0]["domains"]["GFX_0"]["CLK"], 740)
    def test_success(self):
        self.exercise()
    def test_failed_readback_still_restores_limits(self):
        self.exercise(restore_readback_error=True)
    def test_failed_second_set_restores(self):
        self.exercise(fail_set=True)
    def test_interrupt_restores(self):
        self.exercise(interrupted=True)
    def test_missing_mi300x_domains_prevents_write(self):
        self.exercise(no_domain=True)
    def test_resume_appends_clock_sessions_and_excludes_a_second_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            header = json.dumps(dict(pci="pci", gpu="MI300X", requested_mhz=1680)) + "\n"
            with collector.campaign_clock_log(root, "pci", "MI300X", 1680) as log:
                log.write(header)
                with self.assertRaises(BlockingIOError):
                    with collector.campaign_clock_log(root, "pci", "MI300X", 1680):
                        self.fail("concurrent collection")
            with self.assertRaises(ValueError):
                with collector.campaign_clock_log(root, "pci", "MI300X", 1200):
                    self.fail("mixed clocks")
            with collector.campaign_clock_log(root, "pci", "MI300X", 1680) as log:
                log.write(header)
            self.assertEqual((root / "clocks.jsonl").read_text(), header * 2)

    def test_verification_mode_forwarded_to_dispatch_collector(self):
        for gpu, options, expected, warmup, compact in (
                ("AMD Instinct MI300X", [], "off", "false", True),
                ("MI300X", ["--cpu-verify", "on"], "on", "false", True),
                ("MI300X", ["--vector-add-warmup", "true"], "off", "true", True),
                ("MI300X", ["--include-cache-lines"], "off", "false", True),
                ("MI300X", ["--full"], "off", "false", False),
                ("AMD Instinct MI355X", [], "off", "false", True),
                ("MI355X", ["--include-cache-lines"], "off", "false", True),
                ("MI355X", ["--full"], "off", "false", False),
                ("MI300A", [], "off", "false", False)):
            with self.subTest(gpu=gpu, options=options), tempfile.TemporaryDirectory() as directory, ExitStack() as mocks:
                mocks.enter_context(patch.object(sys, "argv", ["collect_rocm.py", "--output", directory, *options]))
                mocks.enter_context(patch.object(collector.shutil, "which", return_value="tool"))
                mocks.enter_context(patch.object(collector, "select_gpu", return_value=(0, "pci", gpu)))
                mocks.enter_context(patch.object(collector.subprocess, "run"))
                mocks.enter_context(patch.object(collector.signal, "signal"))
                mocks.enter_context(patch.object(collector, "run_clamped",
                                                 side_effect=lambda pci, name, mhz, log, collect: collect(None)))
                process = mocks.enter_context(patch.object(collector, "collect_process", return_value=0))
                self.assertEqual(collector.main(), 0)
                command = process.call_args.args[0]
                self.assertEqual(command[command.index("--reps")+1], "5")
                self.assertEqual(process.call_args.args[1]["GPUBENCH_ARCH"],
                                 "gfx950" if "MI355X" in gpu else "gfx942")
                self.assertEqual("--mi300x-compact" in command, compact)
                self.assertEqual("--include-cache-lines" in command, "--include-cache-lines" in options)
                self.assertEqual(command[command.index("--cpu-verify") + 1], expected)
                self.assertEqual(command[command.index("--vector-add-warmup") + 1], warmup)

    def test_inherited_visibility_is_rejected(self):
        with patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "1"}):
            with self.assertRaisesRegex(ValueError, "visibility"):
                collector.select_gpu(0)


if __name__ == "__main__":
    unittest.main()
