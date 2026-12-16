"""Check that tile addressing changes only setup, preserving the temporal loop."""
from pathlib import Path
import re
import subprocess
import sys


def loop(objdump, obj, op):
    text = subprocess.check_output([objdump, "-d", "--mcpu=gfx942", obj], text=True)
    words = []
    for line in text.splitlines():
        if not words and not line.strip().startswith(op):
            continue
        instruction, _, comment = line.partition("//")
        address, code = comment.split(":", 1)
        if not words and int(address, 16) % 64:
            raise ValueError(f"{obj}: misaligned loop")
        words.append(re.findall(r"\b[0-9A-Fa-f]{8}\b", code.split("<")[0]))
        if not words[-1]:
            raise ValueError(f"{obj}: missing encoding for {instruction}")
        if instruction.strip().startswith("s_cbranch_scc1"):
            if len(words) != 6:
                raise ValueError(f"{obj}: expected six instructions per round")
            return words
    raise ValueError(f"{obj}: missing {op} loop")


if __name__ == "__main__":
    for name, op in (("strided_read", "global_load_dword"), ("strided_write", "global_store_dword")):
        path = Path("tier1") / name / "hip"
        baseline = loop(sys.argv[1], path / (name + ".hsaco"), op)
        for suffix in ("_tile", "_tile_interleave"):
            obj = path / (name + suffix + ".hsaco")
            if loop(sys.argv[1], obj, op) != baseline:
                raise ValueError(f"{obj}: loop differs from the temporal byte sweep")
