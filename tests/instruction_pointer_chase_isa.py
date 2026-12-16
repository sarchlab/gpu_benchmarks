"""Check the linked gfx942 instruction-chase geometry and actual branch graph."""

import json
import re
import subprocess
import sys
from pathlib import Path

FUNCTION = re.compile(r"^([0-9a-fA-F]+) <([^>]+)>:$")
INSTRUCTION = re.compile(r"^\s*(.*?)\s*//\s*([0-9a-fA-F]+):\s*([0-9a-fA-F ]+)")
NODE_SIZE = 64
NODES_OFFSET = 256
ENTRY_ALIGNMENT = 8192
PROBES = ("instruction_fetch_probe", "instruction_fetch_control", "instruction_fetch_invalidate")


def disassemble(tool, elf, symbols):
    listing = subprocess.check_output(
        [tool, "-d", "--disassemble-symbols=" + ",".join(symbols), elf], text=True
    )
    functions = {}
    for line in listing.splitlines():
        heading = FUNCTION.match(line)
        if heading:
            address, symbol = heading.groups()
            functions[symbol] = int(address, 16), {}
            continue
        inst = INSTRUCTION.match(line)
        if inst and functions:
            op, address, words = inst.groups()
            functions[symbol][1][int(address, 16)] = op.strip(), len(words.split())
    assert set(functions) == set(symbols), set(symbols) - set(functions)
    return functions


def check_chase(function, blocks, order):
    entry, listing = function
    first = entry + NODES_OFFSET
    gate = first + blocks * NODE_SIZE
    assert entry % ENTRY_ALIGNMENT == 0, entry
    anchor, = (pc + 4 for pc, (op, _) in listing.items() if op == "s_getpc_b64 s[4:5]")
    assert listing[gate][0] == "s_sub_u32 s10, s10, 1"
    assert listing[gate + 4][0] == "s_cmp_eq_u32 s10, 0"
    assert listing[gate + 8][0].startswith("s_cbranch_scc1 ")
    next_target = {}
    for pc in range(first, gate, NODE_SIZE):
        assert listing[pc] == ("s_add_u32 s11, s11, 1", 1)
        assert listing[pc + 12] == ("s_addc_u32 s7, s5, 0", 1)
        assert listing[pc + 16] == ("s_setpc_b64 s[6:7]", 1)
        add, size = listing[pc + 4]
        prefix = "s_add_u32 s6, s4, "
        assert size == 2 and add.startswith(prefix), (add, size)
        next_target[pc] = anchor + int(add[len(prefix):], 0)
        for padding in range(pc + 20, pc + NODE_SIZE, 4):
            assert listing[padding] == ("s_nop 0", 1), listing[padding]

    actual_order = []
    seen = set()
    target = first
    while target != gate:
        assert target in next_target and target not in seen, target
        seen.add(target)
        actual_order.append(target)
        target = next_target[target]
    expected_order = list(range(first, gate, NODE_SIZE))
    assert sorted(actual_order) == expected_order
    assert (actual_order == expected_order) == (order == "sequential")

    stores = [op for op, _ in listing.values() if op.startswith("global_")]
    assert stores == ["global_store_dword v0, v1, s[8:9]"], stores


def check_probe(functions):
    address, instructions = functions[PROBES[0]]
    assert address % 4096 == 0
    assert instructions[address] == ("s_endpgm", 1)
    assert all(op == ("s_nop 0", 1) for pc, op in instructions.items() if pc != address)
    for symbol, first in zip(PROBES[1:], ("s_nop 0", "s_icache_inv")):
        start, listing = functions[symbol]
        assert start % 256 == 0 and start // 4096 == address // 4096 and start != address
        assert listing[start] == (first, 1)
        assert listing[start + 4] == ("s_branch 14", 1)
        assert listing[start + 64] == ("s_endpgm", 1)


def main(tool, elf, manifest):
    params = json.loads(Path(manifest).read_text())
    points = params["scaling_param"]["values"]
    orders, = (p["values"] for p in params["non_scaling_params"] if p["name"] == "target_order")
    cases = {f"instruction_pointer_chase_{n}_{order}": (n, order)
             for n in points for order in orders}
    assert set(cases) == set(params["kernels"])
    functions = disassemble(tool, elf, list(cases) + list(PROBES))
    for name, (blocks, order) in cases.items():
        check_chase(functions[name], blocks, order)
    check_probe(functions)
    print(f"Verified {len(cases)} gfx942 chase entries and {len(PROBES)} first-issue entries")


if __name__ == "__main__":
    main(*sys.argv[1:])
