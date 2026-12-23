"""Keep the calibration matrix bounded, unique, and free of invalid shapes."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cu_issue_plan import ROOT, cases
from loop_wait_layout_plan import cases as layouts

points = list(cases())
for plan in (cases, layouts):
    for mode in ("false", "true"):
        for point in plan(mode):
            assert point["params"]["vector_add_warmup"] == mode
            assert point["env"]["BENCH_PARAM_vector_add_warmup"] == mode
assert Counter(p["benchmark"] for p in points) == {"cu_loop": 132, "cu_grid": 30, "cu_vmem": 768}
assert len({(p["benchmark"], tuple(sorted(p["params"].items()))) for p in points}) == len(points)
for family in ("cu_loop", "cu_grid", "cu_vmem"):
    manifest = json.loads((ROOT / "tier1" / family / "hip/params.json").read_text())
    warmer = next(p for p in manifest["non_scaling_params"] if p["name"] == "vector_add_warmup")
    assert warmer["default"] == "false"
    assert {p["symbol"] for p in points if p["benchmark"] == family} == set(manifest["kernels"])
for p in points:
    assert p["env"]["BENCH_PARAM_vector_add_warmup"] == "false"
    if p["benchmark"] == "cu_vmem":
        k, groups = (int(v[1:]) for v in p["params"]["shape"].split("_"))
        assert groups == 1 or k in (1, 4, 16)
        assert 63 * 8192 + (k-1)*128 + 4 <= 512*1024
print(f"{len(points)} unique supported no-warmer configurations")
