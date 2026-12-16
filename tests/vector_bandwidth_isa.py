#!/usr/bin/env python3
"""Check that each linked gfx942 code object varies only the intended loop controls."""
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path


# SHA-256 of .text in each archived wide-read MI300X code object.
READ_TEXT_HASHES = {
    "x1": "a216f3d6324becae2c367ba5e4fbdbf267bcf59ea3b62411e1ab1683a1700ef6",
    "x2": "6d7655ca3d0ff9dc4976418d927dbf69a8fc8a38dd51f3e287cb7f7e872725a9",
    "x3": "3d13f35ef18f30b9b9b7a8ba139241f32fe323737cbb41dbc744aa4d009c8a3f",
    "x4": "2de32098e5c9076b8b581561aa581c583501a508219c27d9d1f71ae7a7e45f39",
    "2x4": "0494e08dbe7c771d30318bac17822ffd9c826a63ca7174ca116c9b3df1bf5ee6",
}


def verify_read_reference(objdump, path, variant):
    with tempfile.TemporaryDirectory() as tmp:
        destination = Path(tmp) / "text"
        subprocess.run([Path(objdump).with_name("llvm-objcopy"), "--dump-section",
                        f".text={destination}", path, Path(tmp) / "copy.hsaco"], check=True)
        actual = hashlib.sha256(destination.read_bytes()).hexdigest()
        if actual != READ_TEXT_HASHES[variant]:
            raise ValueError(f"{path}: .text differs from the measured wide-read reference")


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
        # The 2x4 store prepares eight values, putting the loop in the next block.
        start = int(instructions[loop_start][1], 16)
        branch_last_byte = int(instructions[branch][1], 16) + 3
        relative = 128 if operation == "write" and variant == "2x4" else 64
        if start - int(entry[1], 16) != relative or start // 64 != branch_last_byte // 64:
            raise ValueError(f"{path}: wide loop fetch layout changed")
        if operation == "read":
            verify_read_reference(objdump, path, variant)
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
