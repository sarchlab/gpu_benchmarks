"""Check shared measurement defaults without a GPU or PyTorch."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common_python"))
with patch.dict(sys.modules, torch=Mock()):
    import bench_timing


class WarmupDefaults(unittest.TestCase):
    def test_python_runner(self):
        for setting, enabled in ((None, False), ("", False), ("false", False), ("true", True)):
            with self.subTest(setting=setting), patch.dict(os.environ, clear=True), \
                    patch.object(bench_timing, "warmer_run") as warmer:
                if setting is not None:
                    os.environ["BENCH_PARAM_vector_add_warmup"] = setting
                target = Mock()
                bench_timing.time_once(target)
                target.assert_called_once_with()
                self.assertEqual(warmer.call_count, int(enabled))

    def test_stock_manifests(self):
        for name in ("params.json", "params_selected.json"):
            found = False
            for path in ROOT.glob(f"tier*/**/{name}"):
                spec = json.loads(path.read_text())
                for control in spec.get("non_scaling_params", []):
                    if control["name"] != "vector_add_warmup":
                        continue
                    found = True
                    with self.subTest(path=path):
                        self.assertEqual(control["default"], "false")
                        expected = ["false", "true"] if name == "params.json" else ["false"]
                        self.assertCountEqual(control["values"], expected)
            self.assertTrue(found, name)


if __name__ == "__main__":
    unittest.main()
