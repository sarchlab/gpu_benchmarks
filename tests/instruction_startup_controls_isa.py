"""Check linked gfx942 entry offsets and the fixed-work page-chase graph."""

import json
from pathlib import Path
import random
import sys

from instruction_pointer_chase_isa import disassemble


def startup(functions):
    target = functions["instruction_startup_target"][0]
    assert target % 4096 == 0
    for suffix, offset in (("target", 0), ("same_region", 2048), ("different_region", 2097152)):
        entry, listing = functions["instruction_startup_" + suffix]
        assert entry == target + offset
        assert listing == {entry: ("s_endpgm", 1)}


def indirect_target(listing, pc, anchor):
    add, width = listing[pc]
    prefix = "s_add_u32 s6, s4, "
    assert width == 2 and add.startswith(prefix), add
    assert listing[pc + 8] == ("s_addc_u32 s7, s5, 0", 1)
    assert listing[pc + 12] == ("s_setpc_b64 s[6:7]", 1)
    return anchor + int(add[len(prefix):], 0)


def page_chase(functions, manifest):
    regions = manifest["scaling_param"]["values"]
    spacings, = (p["values"] for p in manifest["non_scaling_params"]
                 if p["name"] == "region_spacing_bytes")
    cases = {f"instruction_page_chase_{n}_{spacing}": (n, spacing)
             for n in regions for spacing in spacings}
    assert cases.keys() == functions.keys()
    shuffle = list(range(1, 64))
    random.Random(942).shuffle(shuffle)
    order = [0, *shuffle]
    for symbol, (n, spacing) in cases.items():
        entry, listing = functions[symbol]
        assert entry % 8192 == 0
        anchor = entry + 20
        gate = entry + 256
        first = entry + 4096
        nodes = [first + i % n * spacing + 64 * i for i in range(64)]
        assert listing[anchor - 4] == ("s_getpc_b64 s[4:5]", 1)
        assert listing[anchor] == (f"s_branch {(first - anchor - 4) // 4}", 1)
        assert listing[gate] == ("s_sub_u32 s10, s10, 1", 1)
        assert listing[gate + 4] == ("s_cmp_eq_u32 s10, 0", 1)
        assert listing[gate + 8] == ("s_cbranch_scc1 4", 1)
        assert indirect_target(listing, gate + 12, anchor) == first
        pc = first
        for i in order:
            assert pc == nodes[i], (symbol, i, pc)
            assert listing[pc] == ("s_add_u32 s11, s11, 1", 1)
            assert all(listing[padding] == ("s_nop 0", 1)
                       for padding in range(pc + 20, pc + 64, 4))
            pc = indirect_target(listing, pc + 4, anchor)
        assert pc == gate
        stores = [op for op, _ in listing.values() if op.startswith("global_")]
        assert stores == ["global_store_dword v0, v1, s[8:9]"], stores


def main(tool, elf, path):
    manifest = json.loads(Path(path).read_text())
    if manifest["benchmark"] == "instruction_startup":
        # The pair is a host-side event bracket, not a device entry.
        symbols = [name for name in manifest["kernels"] if name != "instruction_startup_pair"]
        functions = disassemble(tool, elf, symbols)
        startup(functions)
    else:
        assert manifest["benchmark"] == "instruction_page_chase"
        functions = disassemble(tool, elf, manifest["kernels"])
        page_chase(functions, manifest)
    print(f"Verified {len(functions)} gfx942 entries for {manifest['benchmark']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
