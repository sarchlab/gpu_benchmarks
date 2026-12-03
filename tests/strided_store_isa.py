#!/usr/bin/env python3
"""Check the timed loop of the strided_store gfx942 code objects, and that the
device code hipcc compiled into the executable (the entry warmer) is gfx942's.

Usage: strided_store_isa.py LLVM_BIN_DIR TEMPORAL.hsaco NON_TEMPORAL.hsaco EXECUTABLE
"""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

LOOP = (r"global_store_dword (v\d+), (v\d+), s\[\d+:\d+\]{policy}\n"
        r"s_sub_u32 (s\d+), \3, 1\n"
        r"s_cmp_lg_u32 \3, 0\n"
        r"s_waitcnt vmcnt\(0\)\n"
        r"v_add_u32(?:_e32)? \2, 1, \2\n"
        r"s_cbranch_scc1 \S+")


def check(listing, non_temporal):
    symbol = re.search(r"^([0-9a-fA-F]+) <strided_store>:$", listing, re.M)
    if not symbol:
        raise ValueError("missing strided_store")
    body = listing[symbol.end():].split("s_endpgm", 1)[0]
    # (mnemonic and operands, address, encoded words, branch-target annotation)
    insts = re.findall(r"^\s*(\w[^\n/]*?)\s+// ([0-9a-fA-F]+): ([0-9A-Fa-f ]+?)(?: (<[^>\n]+>))?$",
                       body, re.M)
    ops = [op for op, *_ in insts]
    if any(re.match(r"(global|flat|buffer|scratch)_load", op) for op in ops):
        raise ValueError(f"vector load in the kernel\n{body}")
    stores = [i for i, op in enumerate(ops) if re.match(r"(global|flat|buffer|scratch)_store", op)]
    branches = [i for i, op in enumerate(ops) if op.startswith("s_cbranch")]
    if len(stores) != 1 or len(branches) != 1:
        raise ValueError(f"expected one vector store and one branch\n{body}")
    first, last = stores[0], branches[0]
    loop = "\n".join(ops[first:last + 1])
    if not re.fullmatch(LOOP.format(policy=" nt" if non_temporal else ""), loop):
        raise ValueError(f"unexpected timed loop\n{loop}")
    # The branch returns to the store, and the loop occupies one 64-byte line.
    start = int(insts[first][1], 16)
    end = int(insts[last][1], 16) + 4 * len(insts[last][2].split())
    target = f"<strided_store+{start - int(symbol[1], 16):#x}>"
    if insts[last][3] != target:
        raise ValueError(f"branch target {insts[last][3]}, expected {target}")
    if start % 64 or end - start > 64:
        raise ValueError(f"loop at {start:#x}..{end:#x} is not within one aligned 64-byte line")
    print(loop)


def check_offload_targets(llvm, executable):
    with tempfile.TemporaryDirectory() as work:
        bundle = Path(work) / "hip.fat"
        # The second path keeps llvm-objcopy from rewriting the executable.
        subprocess.run([llvm / "llvm-objcopy", f"--dump-section=.hip_fatbin={bundle}",
                        executable, Path(work) / "copy"], check=True)
        targets = subprocess.check_output([llvm / "clang-offload-bundler", "--list", "--type=o",
                                           f"--input={bundle}"], text=True).split()
    device = [target for target in targets if not target.startswith("host-")]
    if len(device) != 1 or not re.fullmatch(r"hip\w*-amdgcn-amd-amdhsa--gfx942", device[0]):
        raise ValueError(f"expected one gfx942 device target, found {targets}")
    print(device[0])


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    llvm = Path(sys.argv[1])
    for path, non_temporal in zip(sys.argv[2:4], (False, True)):
        print(f"{path}:")
        check(subprocess.check_output([llvm / "llvm-objdump", "-d", path], text=True), non_temporal)
    print(f"{sys.argv[4]}:")
    check_offload_targets(llvm, sys.argv[4])
