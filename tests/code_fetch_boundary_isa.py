"""Check the admitted gfx942 layouts, lengths and final encodings without a GPU."""
import json
import re
import subprocess
import sys
from pathlib import Path

image, llvm = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads((Path(__file__).resolve().parents[1] /
                       "tier1/code_fetch_boundary/hip/params.json").read_text())


def run(tool, *args):
    return subprocess.check_output([llvm / tool, *args, image], text=True)


counts = sorted(set(range(50, 501, 50)).union(range(127, 131), range(255, 259), range(383, 387)))
offsets = [0xe00, 0xc00, 0xa00]
scaling = manifest["scaling_param"]
non_scaling = {p["name"]: p for p in manifest["non_scaling_params"]}
if (scaling["name"] != "instruction_count" or scaling["values"] != counts or
        non_scaling["entry_offset_bytes"]["values"] != offsets or
        non_scaling["vector_add_warmup"]["values"] != ["false", "true"] or
        non_scaling["vector_add_warmup"]["default"] != "false" or len(non_scaling) != 2):
    sys.exit("Manifest must sweep the instruction counts for the three entry offsets")
names = {f"ifetch_{offset:x}_n{n}" for n in counts for offset in offsets}
symbols = run("llvm-readelf", "--symbols", "--wide")
entries = {name: (int(pc, 16), int(size)) for pc, size, name in
           re.findall(r"^\s*\d+:\s+([\da-fA-F]+)\s+(\d+)\s+FUNC\s+.*\s(ifetch_\w+)$",
                      symbols, re.MULTILINE)}
if names != set(entries) or names != set(manifest["kernels"]):
    sys.exit("Expected all 66 kernels in both the linked binary and manifest")
segments = run("llvm-readelf", "--program-headers", "--wide")
loads = [line.split() for line in segments.splitlines() if line.strip().startswith("LOAD ")]
for n in counts:
    reference = None
    expected = [f"v_mov_b32_e32 v{r}, v0" for r in range(1, 8)]
    expected += [f"v_add_u32_e32 v{i % 8}, 1, v{i % 8}" for i in range(n - 8)]
    expected.append("s_endpgm")
    for offset in offsets:
        name = f"ifetch_{offset:x}_n{n}"
        entry, size = entries[name]
        if entry % 4096 != offset or size != n * 4:
            sys.exit(f"{name}: unexpected entry {entry:#x} or size {size}")
        # Segment alignment preserves the low address bits after loading.
        if not any("E" in seg[6:-1] and int(seg[-1], 16) >= 4096 and
                   int(seg[2], 16) <= entry and entry + size <= int(seg[2], 16) + int(seg[4], 16)
                   for seg in loads):
            sys.exit(f"{name}: expected an executable segment aligned to at least 4 KiB")
        asm = run("llvm-objdump", "-d", "--mcpu=gfx942", f"--start-address={entry}",
                  f"--stop-address={entry + size}")
        rows = re.findall(r"^[ \t]*(\w+[^/\n]*?)\s*//[ \t]*([\da-fA-F]+): ([\da-fA-F]+)[ \t]*$",
                          asm, re.MULTILINE)
        if [" ".join(op.split()) for op, _, _ in rows] != expected:
            sys.exit(f"{name}: expected {n} register instructions including s_endpgm")
        if [int(pc, 16) for _, pc, _ in rows] != list(range(entry, entry + size, 4)):
            sys.exit(f"{name}: instructions must be contiguous dwords")
        words = [int(word, 16) for _, _, word in rows]
        if reference is not None and reference != words:
            sys.exit(f"{name}: instruction bytes differ between layouts")
        reference = words
        print(f"{name}: entry={entry:#x}, size={size}, {n} instructions")
