"""Verify the linked gfx942 loop, including the dependency and NT hint."""
import re
import subprocess
import sys

text = subprocess.check_output([sys.argv[1], "-d", sys.argv[2]], text=True)
symbol = sys.argv[3] if len(sys.argv) > 3 else "l2_index_probe"
body = text.split(f"<{symbol}>:", 1)[1].split("s_endpgm", 1)[0]
ops = [" ".join(line.split("//")[0].split()) for line in body.splitlines() if "//" in line]
load = "global_load_dword v2, v2, s[4:5] nt"
store = "global_store_dwordx2 v0, v[2:3], s[6:7]"
assert [op for op in ops if op.startswith("global_")] == [load, store], ops
i = ops.index(load)
assert ops[i+1:i+5] == [
    "s_waitcnt vmcnt(0)", "v_add_u32_e32 v3, v2, v3",
    "s_sub_u32 s8, s8, 1", "s_cmp_lg_u32 s8, 0",
], ops
assert re.fullmatch(r"s_cbranch_scc1 .+", ops[i+5]), ops
assert ops[i+6:] == [store, "s_waitcnt vmcnt(0)"], ops
