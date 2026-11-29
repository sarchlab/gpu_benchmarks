#!/usr/bin/env python3
"""Check the linked gfx942 benchmark's disassembly (llvm-objdump -d)."""
import re
import sys
from pathlib import Path

def check(disassembly):
    primer = disassembly.split("<l2_overlap_prime>:\n", 1)[1].split("s_endpgm", 1)[0]
    primer_loads = [line.split("//")[0].strip() for line in primer.splitlines()
                    if line.strip().startswith("global_load")]
    if not primer_loads or any(not line.endswith(" nt") for line in primer_loads):
        raise ValueError("primer lacks wave-scope NT vector loads")
    for k in (0, 1, 4, 8, 16, 32, 64):
        name = f"l2_overlap_k{k}"
        start = disassembly.split(f"<{name}>:\n", 1)[1]
        ops = [line.split("//")[0].strip() for line in start.split("s_endpgm", 1)[0].splitlines()]
        first = next(i for i, op in enumerate(ops) if op.startswith("global_"))
        retire = next(i for i in range(first, len(ops)) if ops[i].startswith("s_waitcnt"))
        batch = ops[first:retire]
        requests = [op for op in batch if op.startswith("global_")]
        expected = ["load"] * (1 + k // 2) + ["store"] + ["load"] * (1 + k - k // 2)
        kinds = [re.fullmatch(r"global_(load|store)_dword .* nt", op).group(1) for op in requests]
        if kinds != expected or ops[retire] != "s_waitcnt vmcnt(0)":
            raise ValueError(f"{name}: incorrect VMEM batch or retirement")
        if any(" sc0" in op or " sc1" in op for op in requests):
            raise ValueError(f"{name}: unexpected cache scope")
        if any(not op.startswith(("global_", "v_add_u32")) for op in batch):
            raise ValueError(f"{name}: unexpected wait, branch, scalar or spill in issue sequence")
        dests = [re.match(r"global_load_dword (v\d+),", op).group(1)
                 for op in requests if op.startswith("global_load")]
        if len(set(dests)) != k + 2:
            raise ValueError(f"{name}: load overwrites an outstanding destination")
        for dest in dests:
            if not any(re.fullmatch(rf"v_add_u32(?:_e32|_e64)? v\d+, v\d+, {dest}", op)
                       for op in ops[retire + 1:]):
                raise ValueError(f"{name}: load result {dest} missing from checksum")
        print(f"{name}: {k+2} distinct load results, one store, one batch wait")

if __name__ == "__main__":
    check(Path(sys.argv[1]).read_text())
