#!/usr/bin/env python3
"""Check the complete assembled gfx942 address stream and group control flow."""
import math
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

    def expect(index, instructions):
        if ops[index:index + len(instructions)] != instructions:
            raise ValueError(f"{name} at instruction {index}: expected {instructions}")
        return index + len(instructions)

    def branch_to(index, mnemonic, target_pc):
        target = re.fullmatch(rf"<{name}\+0x([0-9a-f]+)>", records[index][2])
        if (ops[index].split()[0] != mnemonic or target is None or
                int(start[1], 16) + int(target[1], 16) != target_pc):
            raise ValueError(f"{name} at instruction {index}: incorrect {mnemonic} destination")

    # Freeze the precomputed lane/line addressing and check that setup never
    # touches the measured allocation before the group loop.
    setup = ["s_load_dwordx4 s[4:7], s[0:1], 0x0",
             "s_load_dwordx2 s[8:9], s[0:1], 0x10",
             "v_lshlrev_b32_e32 v4, 7, v0", "s_waitcnt lgkmcnt(0)"]
    setup.extend(f"v_add_u32_e32 v{4 + j}, s9, v{3 + j}" for j in range(1, 64))
    if op == "store":
        setup.append("v_mov_b32_e32 v1, v0")
    index = expect(0, setup)
    first = index
    exits = []
    phases = 64 // math.gcd(k, 64)
    for phase in range(phases):
        for slot in range(k):
            addr = 4 + ((phase * k + slot) % 64)
            mem = (f"global_load_dword v{68 + slot}, v{addr}, s[4:5]" if op == "load" else
                   f"global_store_dword v{addr}, v1, s[4:5]")
            index = expect(index, [mem])
        index = expect(index, ["s_waitcnt vmcnt(0)"])
        if op == "store":
            index = expect(index, ["v_add_u32_e32 v1, 64, v1"])
        index = expect(index, ["s_sub_u32 s8, s8, 1", "s_cmp_lg_u32 s8, 0"])
        if phase + 1 == phases:
            branch_to(index, "s_cbranch_scc1", int(records[first][1], 16))
            index += 1
        else:
            branch_to(index, "s_cbranch_scc1", int(records[index + 2][1], 16))
            exits.append(index + 1)
            index += 2

    # Stores finish with s_endpgm immediately. The PC of this four-byte
    # instruction is right after the last conditional branch.
    end_pc = int(records[index - 1][1], 16) + 4
    for branch in exits:
        branch_to(branch, "s_branch", end_pc)
    if op == "load":
        index = expect(index, [f"s_mov_b32 s10, {4 * k}" if 4 * k <= 64 else
                               f"s_mov_b32 s10, 0x{4 * k:x}",
                               "v_mul_lo_u32 v1, s10, v0"])
        for slot in range(k):
            suffix = f" offset:{4 * slot}" if slot else ""
            index = expect(index, [f"global_store_dword v1, v{68 + slot}, s[6:7]{suffix}"])
        index = expect(index, ["s_waitcnt vmcnt(0)"])
    if index != len(ops):
        raise ValueError(f"{name}: unexpected epilogue")
    return end_pc - int(records[first][1], 16)


if __name__ == "__main__":
    listing = subprocess.check_output([str(Path(sys.argv[1]) / "llvm-objdump"), "-d",
                                       "--mcpu=gfx942", sys.argv[2]], text=True)
    sizes = [(check(listing, op, k), op, k) for op in ("load", "store")
             for k in (*range(1, 17), 32, 64)]
    size, op, k = max(sizes)
    print(f"Verified all {len(sizes)} gfx942 loops; largest is {op} K={k} ({size} bytes).")
