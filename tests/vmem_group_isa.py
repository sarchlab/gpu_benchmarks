#!/usr/bin/env python3
"""Verify emitted gfx942 group boundaries, VMEM operands and readback placement."""
from pathlib import Path
import re
import subprocess
import sys


def check(listing, op, k):
    name = f"vmem_{op}_k{k}"
    start = re.search(rf"^([0-9a-f]+) <{name}>:$", listing, re.M)
    if not start:
        raise ValueError(f"missing {name}")
    body = listing[start.end():].split("s_endpgm", 1)[0]
    records = re.findall(r"^\s*([a-z]\w*[^\n/]*?)\s+// ([0-9a-fA-F]+): [\dA-F ]+(?: (<[^>]+>))?$", body, re.M)
    ops = [inst for inst, _, _ in records]
    branches = [i for i, inst in enumerate(ops) if inst.startswith("s_cbranch")]
    if len(branches) != 1:
        raise ValueError(f"{name}: expected one loop branch")
    end = branches[0]
    target = re.fullmatch(rf"<{name}\+0x([0-9a-f]+)>", records[end][2])
    begin = int(start[1], 16) + int(target[1], 16)
    i = next(i for i, (_, address, _) in enumerate(records) if int(address, 16) == begin)
    expected = ([f"global_load_dword v{68+j}, v{4+j}, s[12:13]" for j in range(k)]
                if op == "load" else
                [f"global_store_dword v{4+j}, v1, s[12:13]" for j in range(k)])
    if ops[i:i+2] != ["s_add_u32 s12, s4, s10", "s_addc_u32 s13, s5, 0"]:
        raise ValueError(f"{name}: loop must begin by selecting the group base")
    if ops[i+2:i+3+k] != expected + ["s_waitcnt vmcnt(0)"]:
        raise ValueError(f"{name}: expected {k} consecutive temporal {op}s followed by one wait")
    if any(inst.startswith(("global_", "flat_", "buffer_", "scratch_", "s_waitcnt"))
           for inst in ops[i+3+k:end]):
        raise ValueError(f"{name}: unexpected extra memory operation or wait in group")
    if any(inst.startswith(("global_", "flat_", "buffer_", "scratch_")) for inst in ops[:i]):
        raise ValueError(f"{name}: unexpected measured-address warmup")
    epilogue = [inst for inst in ops[end+1:] if inst.startswith("global_")]
    exports = [f"global_store_dword v1, v{68+j}, s[6:7]" +
               (f" offset:{4*j}" if j else "") for j in range(k)] if op == "load" else []
    if epilogue != exports:
        raise ValueError(f"{name}: final read destinations must be exported after the loop")


if __name__ == "__main__":
    listing = subprocess.check_output([str(Path(sys.argv[1]) / "llvm-objdump"), "-d",
                                       "--mcpu=gfx942", sys.argv[2]], text=True)
    for operation in ("load", "store"):
        for width in (1, 2, 4, 8, 16, 32, 64):
            check(listing, operation, width)
    print("Verified all 14 gfx942 group loops and their epilogues.")
