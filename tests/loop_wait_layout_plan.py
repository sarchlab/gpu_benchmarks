"""Check that the published loop-layout sweep maps to executable kernel entries."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
output = subprocess.check_output([sys.executable, ROOT / "scripts/loop_wait_layout_plan.py"])
plans = [json.loads(line) for line in output.splitlines()]
manifest = json.loads((ROOT / "tier1/loop_wait/hip/params.json").read_text())
expected_env = {
    "BENCH_PARAM_instruction", "BENCH_PARAM_ops_per_iter", "BENCH_PARAM_iterations",
    "BENCH_PARAM_layout", "BENCH_PARAM_num_blocks", "BENCH_PARAM_threads_per_block", "BENCH_PARAM_vector_add_warmup",
}
points = Counter()
for plan in plans:
    assert plan["benchmark"] == "loop_wait"
    p = plan["params"]
    assert plan["executable"] == "tier1/loop_wait/hip/loop_wait"
    assert plan["symbol"] in manifest["kernels"]
    assert p["num_blocks"] == 1 and p["vector_add_warmup"] == "false"
    assert p["instruction"] == "v_add_u32" and p["ops_per_iter"] == 2
    assert plan["env"] == {f"BENCH_PARAM_{key}": str(value) for key, value in p.items()}
    assert set(plan["env"]) == expected_env
    assert plan["symbol"] == f"lw_{p['layout']}_v_add_u32_k2"
    offset = int(p["layout"].split("entry_offset_")[1])
    points[offset, p["threads_per_block"], p["iterations"]] += 1

expected = {
    (offset, threads, count): 1
    for offset in range(0, 257, 4)
    for threads in (64, 1024)
    for count in (64, 128, 256, 512)
}
assert points == expected, points
print(f"{len(points)} verified loop-head layout configurations")
