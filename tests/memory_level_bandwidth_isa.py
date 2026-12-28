#!/usr/bin/env python3
"""Check the timed tile, tail and drains of each memory_level_bandwidth code object."""
import re
import subprocess
import sys
from pathlib import Path

ADVANCE = ["s_add_u32", "s_addc_u32", "s_cmp_eq_u64", "s_cselect_b64"]


def verify(objdump, readobj, arch, path):
    name = path.stem
    match = re.fullmatch(r"memory_level_bandwidth_(read|write)_k(\d+)_(default|device_scope)", name)
    ack = re.fullmatch(r"store_ack_latency_k(1|2|4|8|16|32|64)", name)
    if ack:
        operation, burst, policy = "write", int(ack[1]), "default"
    else:
        operation, burst, policy = match[1], int(match[2]), match[3]
    opcode = "global_load_dwordx4" if operation == "read" else "global_store_dwordx4"
    # These single-entry images start .rodata with the 64-byte KD.
    info = subprocess.check_output([readobj, "--hex-dump=.rodata", "--notes", str(path)], text=True)
    expected = {"gfx942":65536, "gfx950":163840}[arch]
    desc = re.search(r"Hex dump of section '.rodata':\s*0x[0-9a-f]+\s+([0-9a-f]{8})", info, re.I)
    note = re.findall(r"\.group_segment_fixed_size:\s+(\d+)", info)
    if not desc or int.from_bytes(bytes.fromhex(desc[1]), "little") != expected or note != [str(expected)]:
        raise ValueError(f"{name}: expected {expected} bytes of LDS in both descriptor and metadata")
    if ack and (arch != "gfx942" or re.findall(r"\.max_flat_workgroup_size:\s+(\d+)", info) != ["448"]):
        raise ValueError(f"{name}: expected gfx942 and support for seven waves")
    text = subprocess.check_output([objdump, "-d", "--mcpu="+arch, str(path)], text=True)
    entry = int(re.search(r"^([a-f\d]+) <" + name + r">:", text, re.M)[1], 16)
    body = text.split(f"<{name}>:", 1)[1].split("s_endpgm", 1)[0]
    found = re.findall(r"^\s*([a-z]\w*)([^/\n]*?)\s*//\s*([a-fA-F\d]+):[^<\n]*(?:<[^>+]*\+0x([a-f\d]+)>)?",
                       body, re.M)
    rows = [(op, args, int(addr, 16), entry + int(target, 16) if target else None)
            for op, args, addr, target in found]
    ops = [op for op, _, _, _ in rows]

    # The tile loop starts at the first payload access and ends at the backward branch.
    start = ops.index(opcode)
    backward = [i for i, row in enumerate(rows) if row[0] == "s_cbranch_scc1" and row[3] == rows[start][2]]
    if len(backward) != 1:
        raise ValueError(f"{name}: expected one backward branch to the first payload access")
    stop = backward[0]
    tile = ops[start:stop + 1]
    if tile != ([opcode] + ADVANCE) * burst + ["s_waitcnt", "s_sub_u32", "s_cmp_lg_u32", "s_cbranch_scc1"]:
        raise ValueError(f"{name}: tile is not {burst} advancing {opcode} then one drain")
    if rows[stop - 3][1].strip() != "vmcnt(0)":
        raise ValueError(f"{name}: tile drain is not vmcnt(0)")
    if (rows[start][2] - entry) % 64:
        raise ValueError(f"{name}: tile does not start on a 64-byte fetch boundary")

    tail = ops[stop + 1:]
    drain = tail.index("s_waitcnt")
    if tail[:drain] != (["s_cmp_le_u32", "s_cbranch_scc1", opcode] + ADVANCE) * (burst - 1):
        raise ValueError(f"{name}: tail is not up to {burst - 1} guarded accesses")
    # Every tail guard exits to the final drain; zero full tiles enter at the first guard.
    final_drain = rows[stop + 1 + drain][2]
    guards = [row for row in rows[stop + 1:stop + 1 + drain] if row[0] == "s_cbranch_scc1"]
    if any(row[3] != final_drain for row in guards):
        raise ValueError(f"{name}: a tail guard does not branch to the final drain")
    skip = [row for row in rows[:start] if row[0] == "s_cbranch_scc1"]
    if len(skip) != 1 or skip[0][3] != rows[stop + 1][2]:
        raise ValueError(f"{name}: the zero-tile branch does not enter the first tail guard")
    memory = [op for op in ops if op.startswith(("global_", "buffer_", "flat_", "scratch_"))]
    extra = ["global_store_dword"] if operation == "read" else []
    if memory != [opcode] * (2 * burst - 1) + extra:
        raise ValueError(f"{name}: unexpected memory instructions {memory}")
    waits = [args.strip() for op, args, _, _ in rows if op == "s_waitcnt"]
    if waits != ["lgkmcnt(0)"] + ["vmcnt(0)"] * (3 if operation == "read" else 2):
        raise ValueError(f"{name}: unexpected waits {waits}")
    # Payload accesses carry exactly the variant's scope bits; the checksum store carries none.
    want = {"default": set(), "device_scope": {"sc1"}}[policy]
    for op, args, _, _ in rows:
        if op.startswith("global_"):
            bits = set(re.findall(r"\b(sc0|sc1|nt)\b", args))
            if bits != (want if op == opcode else set()):
                raise ValueError(f"{name}: {op} has cache bits {sorted(bits)}")
    print(f"{name}: tile of {burst} {opcode}, guarded tail, drains and {policy} policy verified")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit("usage: memory_level_bandwidth_isa.py objdump readobj arch image...")
    for filename in sys.argv[4:]:
        verify(*sys.argv[1:4], Path(filename))
    print(f"Verified {len(sys.argv) - 4} code objects")
