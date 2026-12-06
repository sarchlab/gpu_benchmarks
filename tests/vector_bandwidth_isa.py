#!/usr/bin/env python3
"""Check that each linked gfx942 code object varies only the intended loop controls."""
import re
import subprocess
import sys
from pathlib import Path


def verify(objdump, path):
    family, operation, variant = path.stem.split("_")
    opcode = "global_load_dword" if operation == "read" else "global_store_dword"
    text = subprocess.check_output([objdump, "-d", "--mcpu=gfx942", str(path)], text=True)
    body = text.split(f"<{path.stem}>:", 1)[1].split("s_endpgm", 1)[0]
    instructions = re.findall(r"^\s*([a-z]\w*.*?)\s+//\s*([a-fA-F\d]+):[^\n]*", body, re.M)
    branch = next(i for i, (op, _) in enumerate(instructions) if op.startswith("s_cbranch"))
    loop_start = next(i for i, (op, _) in enumerate(instructions) if op.startswith("global_"))
    target = re.search(r"s_cbranch[^\n]*<" + path.stem + r"\+0x([a-f\d]+)>", body)
    entry = re.search(r"^([a-f\d]+) <" + path.stem + r">:", text, re.M)
    if int(instructions[loop_start][1], 16) != int(entry[1], 16) + int(target[1], 16):
        raise ValueError(f"{path}: loop does not restart at first memory instruction")
    loop = [op for op, _ in instructions[loop_start:branch]]
    traffic = [op.split()[0] for op in loop if op.startswith("global_")]
    waits = [i for i, op in enumerate(loop) if op == "s_waitcnt vmcnt(0)"]
    if family == "wide":
        expected = opcode if variant == "x1" else opcode + ("x4" if variant == "2x4" else variant)
        if traffic != [expected] * (2 if variant == "2x4" else 1) or len(waits) != 1:
            raise ValueError(f"{path}: incorrect vector opcode count or wait")
        if variant == "2x4" and "offset:16" not in loop[1]:
            raise ValueError(f"{path}: high half must start 16 bytes after the low half")
    else:
        k = int(variant[1:])
        expected = []
        for slot in range(32):
            expected.append(opcode + "x4")
            if k and (slot + 1) % k == 0:
                expected.append("s_waitcnt")
        if [op.split()[0] for op in loop] != expected + ["s_sub_u32", "s_cmp_lg_u32"]:
            raise ValueError(f"{path}: tile changed memory stream or drain interval")
        total_waits = sum(op == "s_waitcnt vmcnt(0)" for op, _ in instructions)
        if total_waits != (32 // k if k else 1) or (k == 0 and instructions[branch+1][0] != "s_waitcnt vmcnt(0)"):
            raise ValueError(f"{path}: incorrect intermediate/final vmcnt(0)")


if __name__ == "__main__":
    for filename in sys.argv[2:]:
        verify(sys.argv[1], Path(filename))
    print(f"Verified {len(sys.argv)-2} vector bandwidth code objects")
