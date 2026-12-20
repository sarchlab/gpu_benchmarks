"""Verify the instruction stream of every linked gfx942 diagnostic symbol."""

import json
from pathlib import Path
import sys

from instruction_pointer_chase_isa import disassemble


def target(pc, op):
    # llvm-objdump may print the signed branch displacement as an unsigned word.
    offset = int(op.split()[1], 0) & 0xffff
    return pc + 4 + 4 * (offset - 65536 if offset >= 32768 else offset)


def node_offset(op):
    # ROCm 10.2 distinguishes an encoded literal from an inline constant
    # with the same value. Earlier llvm-objdump versions print both bare.
    prefix = "s_add_u32 s6, s4, "
    assert op.startswith(prefix)
    value = op[len(prefix):]
    if value.startswith("lit(") and value.endswith(")"):
        value = value[4:-1]
    return int(value, 0)


def interference(entry, listing):
    assert entry % 8192 == 0
    instructions = {pc: x[0] for pc, x in listing.items()}
    ops = list(instructions.values())
    assert ops.count("s_barrier") == 1 and ops.count("s_setpc_b64 s[6:7]") == 33
    assert "s_lshl_b32 s14, s11, 16" in ops and "s_mov_b32 s14, 0" in ops
    assert instructions[entry + 256] == "s_add_u32 s3, s3, 1"
    for pos, dest in [(260, 384), (392, 256)]:
        assert target(entry + pos, instructions[entry + pos]) == entry + dest
    anchor, = (pc + 4 for pc, op in instructions.items() if op == "s_getpc_b64 s[4:5]")
    gate, = (pc for pc, op in instructions.items() if op == "s_cmp_lg_u32 s12, 0")
    orders = []
    for tag in (0, 1):
        base = entry + 4096 + tag * 65536
        nodes = {base + 4160 * n: n for n in range(16)}
        order = []
        pc = base
        for _ in range(16):
            order.append(nodes[pc])
            if pc == base:
                assert instructions[pc] == f"s_mov_b32 s15, {tag}"
                assert instructions[pc + 4] == "s_lshl_b32 s15, s15, 16"
                assert instructions[pc + 8] == "s_add_u32 s3, s3, s15"
                pc += 12
            assert instructions[pc] == "s_add_u32 s3, s3, 1"
            addr = instructions[pc + 4]
            assert listing[pc + 4][1] == 2
            assert instructions[pc + 12] == "s_addc_u32 s7, s5, 0"
            assert instructions[pc + 16] == "s_setpc_b64 s[6:7]"
            pc = anchor + node_offset(addr)
        assert pc == gate and sorted(order) == list(range(16))
        orders.append(order)
    assert orders[0] == orders[1] and orders[0] != sorted(orders[0])


def matrix(name, body):
    _, dtype, chains = name.split("_")
    chains = int(chains[1:])
    suffix = {"fp16": "16_f16", "bf16": "16_bf16", "fp8": "32_fp8_fp8"}[dtype]
    assert len(body) == 16
    for i, op in enumerate(body):
        first = 8 + (i % chains) * 4
        c = f"v[{first}:{first + 3}]"
        assert op == f"v_mfma_f32_16x16x{suffix} {c}, v[2:3], v[4:5], {c}", op


def scalar(name, before, body):
    assert "s_mov_b64 exec, 1" in before
    init = [op for op in before if "glc" in op]
    expected = {"poll_store": "s_store_dword", "poll_dec": "s_atomic_dec"}.get(name)
    if expected:
        assert init == [f"{expected} s6, s[8:9], 0x0 glc"]
        assert before[before.index(init[0]) + 1] == "s_waitcnt lgkmcnt(0)"
    else:
        assert not init
    ops = {
        "service_dec": ["s_mov_b32 s7, s6", "s_atomic_dec s7, s[8:9], 0x0 glc",
                        "s_waitcnt lgkmcnt(0)"],
        "service_add": ["global_atomic_add v2, v0, v1, s[8:9] sc0", "s_waitcnt vmcnt(0)",
                        "v_readfirstlane_b32 s7, v2"],
    }.get(name, ["s_load_dword s7, s[8:9], 0x0 glc", "s_waitcnt lgkmcnt(0)"])
    assert body == [*ops, "s_add_u32 s5, s5, s7"], body


def check(name, entry, listing):
    if name == "instruction_fetch_interference":
        interference(entry, listing)
        return
    branch, = (pc for pc, (op, _) in listing.items() if op.startswith("s_cbranch_scc1 "))
    head = target(branch, listing[branch][0])
    assert entry <= head < branch and head % 64 == 0
    before = [op for pc, (op, _) in listing.items() if pc < head]
    body = [op for pc, (op, _) in listing.items() if head <= pc < branch]
    is_matrix = name.startswith("mfma_")
    reg, delta = ("s6", 16) if is_matrix else ("s12", 1)
    assert body[-2:] == [f"s_sub_u32 {reg}, {reg}, {delta}", f"s_cmp_lg_u32 {reg}, 0"]
    if is_matrix:
        matrix(name, body[:-2])
    else:
        scalar(name, before, body[:-2])


if __name__ == "__main__":
    tool, elf, path = sys.argv[1:]
    symbols = json.loads(Path(path).read_text())["kernels"]
    for name, (entry, listing) in disassemble(tool, elf, symbols).items():
        check(name, entry, listing)
    print(f"Checked {len(symbols)} gfx942 kernels in {elf}")
