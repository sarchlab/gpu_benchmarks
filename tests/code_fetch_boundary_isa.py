"""Check the final gfx942 code layout and encodings without a GPU."""
import re
import subprocess
import sys
from pathlib import Path

image, llvm = Path(sys.argv[1]), Path(sys.argv[2])


def run(tool, *args):
    return subprocess.check_output([llvm / tool, *args, image], text=True)


symbols = run("llvm-readelf", "--symbols", "--wide")
segments = run("llvm-readelf", "--program-headers", "--wide")
expected_ops = ["v_mov_b32_e32"] * 7 + ["v_add_u32_e32"] * 504 + ["s_endpgm"]
reference = None
for offset in (0x400, 0xc00, 0xe00):
    name = f"ifetch_{offset:x}"
    symbol = re.search(rf"^\s*\d+:\s+([0-9a-fA-F]+)\s+(\d+)\s+FUNC\s+.*\s{name}$",
                       symbols, re.MULTILINE)
    if not symbol:
        sys.exit(f"Missing kernel symbol {name}")
    entry, size = int(symbol[1], 16), int(symbol[2])
    if entry % 4096 != offset or size != 2048:
        sys.exit(f"{name}: unexpected entry {entry:#x} or size {size}")
    # The loader must preserve the low address bits of the executable segment.
    loads = [line.split() for line in segments.splitlines() if line.strip().startswith("LOAD ")]
    if not any("E" in seg[6:-1] and int(seg[-1], 16) >= 4096 and
               int(seg[2], 16) <= entry and entry + size <= int(seg[2], 16) + int(seg[4], 16)
               for seg in loads):
        sys.exit(f"{name}: requires an executable LOAD segment with at least 4 KiB alignment")
    asm = run("llvm-objdump", "-d", "--mcpu=gfx942", f"--start-address={entry}",
              f"--stop-address={entry + size}")
    rows = re.findall(r"^[ \t]*(\w+)[ \t]+[^/\n]*?//[ \t]*([\da-fA-F]+): ([\da-fA-F ]+)[ \t]*$",
                      asm, re.MULTILINE)
    if [op for op, _, _ in rows] != expected_ops:
        sys.exit(f"{name}: unexpected instruction sequence")
    if [int(pc, 16) for _, pc, _ in rows] != list(range(entry, entry + size, 4)):
        sys.exit(f"{name}: expected a straight line of 512 dwords")
    words = [int(word, 16) for _, _, word in rows]
    if reference is not None and reference != words:
        sys.exit(f"{name}: instruction bytes differ between layouts")
    reference = words
    print(f"{name}: entry={entry:#x}, size={size}, {len(words)} instructions")
