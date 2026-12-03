"""Check the linked instruction loops against the published gfx942 sweep."""
import json
import re
import subprocess
import sys
from pathlib import Path

image, llvm = Path(sys.argv[1]), Path(sys.argv[2])
params = json.loads((Path(__file__).resolve().parents[1] /
                     "tier1/code_fetch_loop/hip/params.json").read_text())


def run(tool, *args):
    return subprocess.check_output([llvm / tool, *args, image], text=True)


counts = sorted({(1 << power) + extra for power in range(16) for extra in (0, 1)} | {384, 385})
offsets = [0xe00, 0xc00, 0xa00]
axes = {p["name"]: p for p in params["non_scaling_params"]}
if (params["scaling_param"]["name"] != "body_instructions" or
        params["scaling_param"]["values"] != counts or axes["body_offset_bytes"]["values"] != offsets or
        axes["iterations"]["values"] != [100, 1000] or axes["vector_add_warmup"]["default"] != "false"):
    sys.exit("Invalid code_fetch_loop sweep")

symbols = run("llvm-readelf", "--symbols", "--wide")
entries = {name: (int(pc, 16), int(size)) for pc, size, name in
           re.findall(r"^\s*\d+:\s+([\da-fA-F]+)\s+(\d+)\s+FUNC\s+.*\s(ifetch_loop_\w+)$",
                      symbols, re.MULTILINE)}
names = {f"ifetch_loop_{offset:x}_n{n}" for n in counts for offset in offsets}
metadata = run("llvm-readelf", "--notes")
descriptors = set(re.findall(r"^\s*\.symbol:\s+(ifetch_loop_\w+)\.kd\s*$", metadata, re.MULTILINE))
if set(entries) != names or set(params["kernels"]) != names or descriptors != names:
    sys.exit("Kernel symbols, descriptor metadata and manifest must cover the same 99 kernels")

segments = [line.split() for line in run("llvm-readelf", "--program-headers", "--wide").splitlines()
            if line.strip().startswith("LOAD ")]
for n in counts:
    baseline = None
    for offset in offsets:
        name = f"ifetch_loop_{offset:x}_n{n}"
        entry, size = entries[name]
        if not any("E" in seg[6:-1] and int(seg[-1], 16) >= 4096 and
                   int(seg[2], 16) <= entry and entry + size <= int(seg[2], 16) + int(seg[4], 16)
                   for seg in segments):
            sys.exit(f"{name}: expected a 4 KiB aligned executable segment")
        body = entry + 256
        tail = body + n * 4
        if body % 4096 != offset or entry + size != tail + 32:
            sys.exit(f"{name}: wrong loop placement or symbol length")
        asm = run("llvm-objdump", "-d", "--mcpu=gfx942", f"--start-address={entry}",
                  f"--stop-address={entry + size}")
        rows = {int(pc, 16): (" ".join(op.split()), words.strip()) for op, pc, words in
                re.findall(r"^[ \t]*(\w+[^/\n]*?)[ \t]*//[ \t]*([\da-fA-F]+): ([\da-fA-F ]+)",
                           asm, re.MULTILINE)}
        prebranch = [(pc, op) for pc, (op, _) in rows.items() if op.startswith("s_branch ")]
        if len(prebranch) != 1:
            sys.exit(f"{name}: expected one branch over alignment padding")
        pc, op = prebranch[0]
        if pc + 4 + int(op.split()[1], 0) * 4 != body - 4:
            sys.exit(f"{name}: setup does not branch to getpc")
        expected = {body - 4: "s_getpc_b64 s[6:7]"}
        for i in range(n):
            expected[body + i * 4] = f"v_add_u32_e32 v{i % 8}, 1, v{i % 8}"
        expected.update({tail: "s_sub_u32 s2, s2, 1", tail + 4: "s_cmp_lg_u32 s2, 0",
                         tail + 8: "s_cbranch_scc0 1", tail + 12: "s_setpc_b64 s[6:7]",
                         tail + 16: "global_store_dword v8, v0, s[4:5]",
                         tail + 24: "s_waitcnt vmcnt(0)", tail + 28: "s_endpgm"})
        for pc, expected_op in expected.items():
            if pc not in rows or rows[pc][0] != expected_op:
                sys.exit(f"{name} at {pc:#x}: expected {expected_op}, got {rows.get(pc)}")
        words = [encoding for _, encoding in rows.values()]
        if baseline is not None and words != baseline:
            sys.exit(f"{name}: machine code differs between placements")
        baseline = words
        print(f"{name}: body={body:#x}, control={tail:#x}, backedge={tail+12:#x}, adds={n}")
