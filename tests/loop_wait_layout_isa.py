"""Check final linked gfx942 branch targets and hot code in llvm-objdump -d output."""
from pathlib import Path
import re
import sys

HEADER = re.compile(r"^([0-9a-f]+) <lw_entry_offset_(\d+)_v_add_u32_k2>:$", re.M)
INST = re.compile(r"^\s*(\w+) .*?// ([0-9A-F]+): ([0-9A-F]{8})", re.M)


def target(pc, word):
    displacement = word & 0xffff
    if displacement >= 0x8000:
        displacement -= 0x10000
    return pc + 4 + displacement * 4


def verify(disassembly):
    kernels = list(HEADER.finditer(disassembly))
    assert [int(kernel[2]) for kernel in kernels] == list(range(0, 257, 4))
    reference = None
    for index, kernel in enumerate(kernels):
        entry = int(kernel[1], 16)
        offset = int(kernel[2])
        assert entry % 256 == 0
        head = entry + 256 + offset
        end = kernels[index + 1].start() if index + 1 < len(kernels) else len(disassembly)
        body = {}
        for match in INST.finditer(disassembly, kernel.end(), end):
            op, pc, word = match.groups()
            body[int(pc, 16)] = (op, int(word, 16))
            if op == "s_endpgm":
                break
        branches = [(pc, word) for pc, (op, word) in body.items() if op == "s_branch"]
        assert len(branches) == 1
        branch_pc, branch = branches[0]
        assert target(branch_pc, branch) == head
        assert all(body[pc][0] == "s_nop" for pc in range(branch_pc + 4, head, 4))
        ops = [body[pc] for pc in range(head, head + 20, 4)]
        assert [op for op, _ in ops] == [
            "v_add_u32_e32", "v_add_u32_e32", "s_add_i32", "s_cmp_lg_u32", "s_cbranch_scc1"
        ]
        assert target(head + 16, ops[-1][1]) == head
        if reference is None:
            reference = ops
        assert ops == reference
    print(f"Verified {len(kernels)} loop heads at entry + 256 + offset, with identical hot ISA.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).read_text())
