"""Check every gfx942 pair in the assembled object against the 1,152-case manifest."""
import itertools
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HEADER = re.compile(r"^([0-9a-fA-F]+) <(seq_\w+)>:$", re.M)
INST = re.compile(r"^\s*(\w+.*?)\s+//\s*([0-9A-Fa-f]+):\s+([0-9A-Fa-f]{8})", re.M)


def expected(pair, dependent, gap):
    addr = "v10" if dependent else "v6"
    mask = "vcc" if dependent else "s[8:9]"
    ops = {
        "valu_valu": ("v_add_u32_e32 v10, 1, v4",
                      "v_xor_b32_e32 v3, 4, " + ("v10" if dependent else "v5")),
        "valu_salu": ("v_cmp_lt_i32_e32 vcc, -1, v0",
                      "s_and_b64 s[12:13], 1, " + ("vcc" if dependent else "s[10:11]"),
                      "v_mov_b32_e32 v3, s12"),
        "valu_branch": (f"v_cmp_lt_i32_e64 {mask}, -1, v0", "s_cbranch_vccz 1"),
        "salu_valu": ("s_add_u32 s8, s6, 1",
                      "v_xor_b32_e32 v3, " + ("s8" if dependent else "s7") + ", v4"),
        "salu_branch": ("s_mov_b64 " + ("exec" if dependent else "s[8:9]") + ", -1", "s_cbranch_execz 1"),
        "valu_vmem": ("v_lshlrev_b32_e32 v10, 3, v0",
                      f"global_load_dword v3, {addr}, s[4:5]", "s_waitcnt vmcnt(0)"),
        "valu_lds": ("v_lshlrev_b32_e32 v10, 2, v0",
                     f"ds_read_b32 v3, {addr}", "s_waitcnt lgkmcnt(0)"),
        "firstlane": ("v_readfirstlane_b32 s8, v5",
                      "s_add_u32 s12, " + ("s8" if dependent else "s7") + ", 1", "v_mov_b32_e32 v3, s12"),
    }[pair]
    filler = "v_lshlrev_b32_e32 v{}, 1, v4" if pair == "valu_valu" else "v_add_u32_e32 v{}, v4, v5"
    return [ops[0], *(filler.format(16 + i % 16) for i in range(gap)), *ops[1:],
            "v_add_u32_e32 v2, v2, v3", "s_add_i32 s3, s3, -1", "s_cmp_lg_u32 s3, 0"]


def verify(listing):
    spec = json.loads((ROOT / "tier1/instruction_sequence/hip/params.json").read_text())
    fixed = {p["name"]: p["values"] for p in spec["non_scaling_params"]}
    assert spec["scaling_param"]["values"] == [1024, 4096, 16384]
    assert fixed["num_waves"] == [1, 4, 16] and fixed["num_blocks"] == [1]
    assert fixed["instruction_gap"] == [0, 1, 2, 3, 4, 8, 16, 64]
    assert fixed["dependency"] == ["dependent", "independent"]
    variants = {f"seq_{pair}_{mode}_g{gap}": (pair, mode == "dependent", gap)
                for pair, mode, gap in itertools.product(fixed["instruction_pair"],
                                                         fixed["dependency"], fixed["instruction_gap"])}
    headers = list(HEADER.finditer(listing))
    assert len(headers) == len(variants) == len(spec["kernels"]) == 128
    assert {m[2] for m in headers} == set(variants) == set(spec["kernels"])
    for i, symbol in enumerate(headers):
        entry, name = int(symbol[1], 16), symbol[2]
        assert entry % 256 == 0
        end = headers[i+1].start() if i+1 < len(headers) else len(listing)
        ins = {}
        for op, pc, word in INST.findall(listing[symbol.end():end]):
            ins[int(pc, 16)] = (" ".join(op.split()), int(word, 16))
            if op == "s_endpgm":
                break
        tail, = (pc for pc, (op, _) in ins.items() if op.startswith("s_cbranch_scc1 "))
        head = tail + 4 + 4 * ((ins[tail][1] & 65535) - 65536)
        assert head == entry + 64, name
        prefix = [op for pc, (op, _) in ins.items() if pc < head]
        assert "s_mov_b64 vcc, -1" in prefix
        if variants[name][0] == "salu_branch":
            assert "s_mov_b64 exec, -1" in prefix
        body = [op for pc, (op, _) in ins.items() if head <= pc < tail]
        assert body == expected(*variants[name]), (name, body)
    print("Verified 128 aligned instruction sequences, including filler operands and branch targets.")


if __name__ == "__main__":
    verify(subprocess.check_output([sys.argv[1], "-d", "--mcpu=gfx942", sys.argv[2]], text=True))
