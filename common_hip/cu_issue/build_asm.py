#!/usr/bin/env python3
"""Instantiate the hand-written gfx942 bodies and declare their launch ABI."""
import json
import re
import sys
from pathlib import Path


def body(family, symbol):
    program = symbol.removeprefix(family + "_")
    if family == "cu_grid":
        return f"grid_body {symbol}, {program}", 12
    if family == "cu_loop":
        if program in ("loop_only", "compare_branch"):
            kind = "compare" if program == "compare_branch" else "empty"
            return f"loop_body {symbol}, {kind}, 0, 0", 12
        kind, dep, k = program.split("_")
        return f"loop_body {symbol}, {kind}, {int(k[1:])}, {int(dep == 'independent')}", 12
    mode, k = re.fullmatch(r"(read|write|control_read|control_write)_k(\d+)", program).groups()
    k = int(k)
    return f"vmem_body {symbol}, {mode}, {k}, {int(mode.endswith('read'))}, {int(mode.startswith('control'))}", 8 + 2*k


def main(manifest):
    family, symbols = manifest["benchmark"], manifest["kernels"]
    print(Path(__file__).with_name("kernels.S").read_text())
    entries = []
    args = [{".offset": i*8, ".size": 8, ".value_kind": "global_buffer", ".address_space": "global"}
            for i in range(2)] + [{".offset": i, ".size": 4, ".value_kind": "by_value"} for i in (16,20,24)]
    for symbol in symbols:
        invocation, vgprs = body(family, symbol)
        print(invocation)
        print(f"""    .section .rodata,"a",@progbits
    .p2align 6
    .amdhsa_kernel {symbol}
        .amdhsa_group_segment_fixed_size 0
        .amdhsa_private_segment_fixed_size 0
        .amdhsa_kernarg_size 32
        .amdhsa_user_sgpr_kernarg_segment_ptr 1
        .amdhsa_system_sgpr_workgroup_id_x 1
        .amdhsa_system_vgpr_workitem_id 0
        .amdhsa_next_free_vgpr {vgprs}
        .amdhsa_accum_offset {(vgprs+3)//4*4}
        .amdhsa_next_free_sgpr 18
    .end_amdhsa_kernel""")
        entries.append({".name":symbol, ".symbol":symbol+".kd", ".args":args, ".kernarg_segment_size":32,
                        ".kernarg_segment_align":8, ".group_segment_fixed_size":0, ".private_segment_fixed_size":0,
                        ".sgpr_count":18, ".vgpr_count":vgprs, ".agpr_count":0, ".wavefront_size":64,
                        ".max_flat_workgroup_size":{"cu_loop":1024,"cu_grid":256,"cu_vmem":64}[family],
                        ".uniform_work_group_size":1})
    print('.text\n.p2alignl 6, 0xbf800000\n.fill 256, 4, 0xbf800000\n.amdgpu_metadata')
    print(json.dumps({"amdhsa.version":[1,2],"amdhsa.kernels":entries}))
    print('.end_amdgpu_metadata\n.section ".note.GNU-stack","",@progbits')


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))
