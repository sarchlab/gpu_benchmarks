"""Check the measured loop in the gfx942 code object embedded by hipcc."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def disassemble(llvm, binary):
    with tempfile.TemporaryDirectory() as work:
        fat = Path(work) / "hip.fat"
        obj = Path(work) / "gfx942.hsaco"
        subprocess.run([llvm / "llvm-objcopy", f"--dump-section=.hip_fatbin={fat}",
                        binary], check=True)
        subprocess.run([llvm / "clang-offload-bundler", "-unbundle", "-type=o",
                        "-targets=hipv4-amdgcn-amd-amdhsa--gfx942", f"-input={fat}",
                        f"-output={obj}"], check=True)
        return subprocess.check_output([llvm / "llvm-objdump", "-d", "--demangle", obj], text=True)


def check_vector(listing):

    symbol = re.search(r"^([0-9a-fA-F]+) <vector_pointer_chase_kernel>:$", listing, re.M)
    if not symbol:
        raise ValueError("missing vector_pointer_chase_kernel")
    body = listing[symbol.end():].split("s_endpgm", 1)[0]
    instructions = re.findall(r"^\s*(\w[^\n/]*?)\s+// ([0-9a-fA-F]+):[^\n]*$", body, re.M)
    loads = [i for i, (op, _) in enumerate(instructions) if op.startswith("global_load")]
    if len(loads) != 1:
        raise ValueError(f"expected one VMEM load in kernel\n{body}")
    start = loads[0]
    # LLVM annotates the branch target relative to the kernel symbol.
    offset = int(instructions[start][1], 16) - int(symbol[1], 16)
    loop = "\n".join(op for op, _ in instructions[start:start + 5])
    pattern = (r"global_load_dword (v\d+), \1, s\[\d+:\d+\]\n"
               r"s_waitcnt vmcnt\(0\)\ns_sub_u32 (s\d+), \2, 1\n"
               r"s_cmp_lg_u32 \2, 0\ns_cbranch_scc1 [-\d]+")
    branches = [line for line in body.splitlines() if "s_cbranch_scc1" in line]
    target = f"<vector_pointer_chase_kernel+{offset:#x}>"
    if not re.fullmatch(pattern, loop) or len(branches) != 1 or target not in branches[0]:
        raise ValueError(f"expected cacheable self-dependent load and VMEM wait on every lap\n{body}")
    print(loop)


if __name__ == "__main__":
    llvm = Path(sys.argv[1])
    check_vector(disassemble(llvm, Path(sys.argv[2])))
    if len(sys.argv) == 4:
        # The compiler selects this kernel's memory path. Record the actual
        # loop, including its wait and backedge, for the build under test.
        listing = disassemble(llvm, Path(sys.argv[3]))
        legacy = re.search(r"^\w+ <pointer_chase_kernel\([^\n]*\)>:\n(.*?)\bs_endpgm\b",
                           listing, re.M | re.S)
        if not legacy:
            raise ValueError("missing original HIP pointer_chase_kernel")
        print(legacy[0])
