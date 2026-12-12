"""Generate a position-independent gfx942 branch chain for each manifest case."""

import argparse
import json
import random
from pathlib import Path

NODE_BYTES = 64
VGPRS = 2
SGPRS = 12
PROBES = ("instruction_fetch_probe", "instruction_fetch_control", "instruction_fetch_invalidate")


def target_chain(blocks, order):
    """Return one full traversal starting from the same entry block."""
    tail = list(range(1, blocks))
    if order == "shuffled":
        random.Random(942).shuffle(tail)
    return [0, *tail]


def descriptor(symbol, has_args=True):
    return f"""
.section .rodata,"a",@progbits
.p2align 6
.amdhsa_kernel {symbol}
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size {16 if has_args else 0}
    .amdhsa_user_sgpr_kernarg_segment_ptr {int(has_args)}
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr {VGPRS if has_args else 0}
    .amdhsa_accum_offset 4
    .amdhsa_next_free_sgpr {SGPRS if has_args else 0}
.end_amdhsa_kernel
"""


def entry(symbol, alignment=8):
    return f"""
.text
.p2alignl {alignment}, 0xbf800000
.globl {symbol}
.protected {symbol}
.type {symbol},@function
{symbol}:
"""


def chase_kernel(blocks, order, *, symbol=None, offsets=None):
    symbol = symbol or f"instruction_pointer_chase_{blocks}_{order}"
    anchor = f".L{symbol}_base"
    node = f".L{symbol}_node"
    gate = f".L{symbol}_gate"
    done = f".L{symbol}_done"
    chain = target_chain(blocks, order)
    successor = dict(zip(chain, [*(f"{node}{i}" for i in chain[1:]), gate]))

    segments = [
        entry(symbol, 13),
        f"""
    s_load_dwordx4 s[8:11], s[0:1], 0
    s_waitcnt lgkmcnt(0)
    s_mov_b32 s11, 0
    s_getpc_b64 s[4:5]
{anchor}:
    s_branch {node}0
""",
    ]
    gate_code = f"""{gate}:
    s_sub_u32 s10, s10, 1
    s_cmp_eq_u32 s10, 0
    s_cbranch_scc1 {done}
    s_add_u32 s6, s4, ({node}0 - {anchor})
    s_addc_u32 s7, s5, 0
    s_setpc_b64 s[6:7]
{done}:
    s_mov_b64 exec, 1
    v_mov_b32 v0, 0
    v_mov_b32 v1, s11
    global_store_dword v0, v1, s[8:9]
    s_waitcnt vmcnt(0)
    s_endpgm
"""
    if offsets is None:
        segments.append("    .p2alignl 8, 0xbf800000\n")
        ordered_nodes = range(blocks)
    else:
        # Keep the restart and result store in the entry region. A gap is
        # never executed, so zero-fill it and keep only each node NOP-padded.
        segments.extend(("    .p2alignl 8, 0xbf800000\n", gate_code))
        ordered_nodes = sorted(range(blocks), key=offsets.__getitem__)
    for i in ordered_nodes:
        if offsets is not None:
            segments.append(f"    .org {symbol} + {offsets[i]}\n")
        segments.append(f"""{node}{i}:
    s_add_u32 s11, s11, 1
    s_add_u32 s6, s4, ({successor[i]} - {anchor})
    s_addc_u32 s7, s5, 0
    s_setpc_b64 s[6:7]
    .p2alignl 6, 0xbf800000
""")
    if offsets is None:
        segments.append(gate_code)
    segments.append(f".size {symbol}, .-{symbol}\n")
    segments.append(descriptor(symbol))
    return symbol, "".join(segments)


def metadata(symbol, has_args):
    args = """    .args:
      - { .name: output, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: passes, .offset: 8, .size: 4, .value_kind: by_value }
""" if has_args else ""
    return f"""  - .name: {symbol}
    .symbol: {symbol}.kd
{args}    .kernarg_segment_size: {16 if has_args else 0}
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: {SGPRS if has_args else 0}
    .vgpr_count: {VGPRS if has_args else 0}
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
"""


def probe_kernels():
    result = [entry(PROBES[0], 12), f"    s_endpgm\n.size {PROBES[0]}, .-{PROBES[0]}\n"]
    for symbol, op in zip(PROBES[1:], ("s_nop 0", "s_icache_inv")):
        # Place the two conditioners away from the probe's cache line, but
        # in its same 4 KiB code region. Both execute a taken branch.
        result += [entry(symbol), f"""    {op}
    s_branch .L{symbol}_finish
    .p2alignl 6, 0xbf800000
.L{symbol}_finish:
    s_endpgm
.size {symbol}, .-{symbol}
"""]
    return "".join(result + [descriptor(symbol, False) for symbol in PROBES])


def assemble_kernels(cases, include_probes=False):
    assembly = [".amdhsa_code_object_version 6\n"]
    kernels = []
    for symbol, code in cases:
        kernels.append(symbol)
        assembly.append(code)

    if include_probes:
        assembly.append(probe_kernels())
    assembly.append(".amdgpu_metadata\n---\namdhsa.version: [1, 2]\namdhsa.kernels:\n")
    assembly.extend(metadata(symbol, True) for symbol in kernels)
    if include_probes:
        assembly.extend(metadata(symbol, False) for symbol in PROBES)
    assembly.append('...\n.end_amdgpu_metadata\n.section ".note.GNU-stack","",@progbits\n')
    return "".join(assembly)


def generate_header(block_counts, orders, passes, defaults):
    return (
        "// Generated from params.json.\n#pragma once\n"
        f"constexpr unsigned node_bytes = {NODE_BYTES};\n"
        f"constexpr unsigned valid_blocks[] = {{{', '.join(map(str, block_counts))}}};\n"
        f"constexpr unsigned valid_passes[] = {{{', '.join(map(str, passes))}}};\n"
        f"constexpr unsigned default_blocks = {block_counts[0]};\n"
        f"constexpr unsigned default_passes = {defaults['passes']};\n"
        f'constexpr const char *default_order = "{defaults["target_order"]}";\n'
        f"constexpr const char *valid_orders[] = {{{', '.join(json.dumps(order) for order in orders)}}};\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--header", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    params = {p["name"]: p for p in manifest["non_scaling_params"]}
    blocks = manifest["scaling_param"]["values"]
    orders = params["target_order"]["values"]
    if args.header:
        defaults = {name: param["default"] for name, param in params.items()}
        result = generate_header(blocks, orders, params["passes"]["values"], defaults)
    else:
        cases = (chase_kernel(count, order) for count in blocks for order in orders)
        result = assemble_kernels(cases, include_probes=True)
    args.output.write_text(result)


if __name__ == "__main__":
    main()
