// The original symbol starts 256 B past the page boundary. The wave-clock
// probe consumes that space, preserving the body in both code objects.
.amdhsa_code_object_version 6

.macro layout name, shift
    .text
    .p2alignl 13, 0xbf800000
    .rept 64
    s_nop 0
    .endr
    .globl \name
    .protected \name
    .type \name,@function
\name:
    // Compatibility entry for a runtime without CP kernarg preloading.
    s_mov_b32 s13, s2
    s_mov_b32 s14, s3
    s_mov_b32 s15, s4
    s_load_dwordx2 s[2:3], s[0:1], 0
    s_load_dwordx4 s[4:7], s[0:1], 8
    s_load_dwordx4 s[8:11], s[0:1], 24
    s_load_dword s12, s[0:1], 40
    s_waitcnt lgkmcnt(0)
    .p2alignl 8, 0xbf800000
    s_mov_b32 s71, s13
    s_branch .Lbody\@
.Lerror\@:
    // Only a failed wave writes. Its dword is separate from every other
    // wave and from the other launch. The setup advanced kernarg by 16.
    s_load_dwordx2 s[4:5], s[0:1], 88
    s_mov_b64 exec, 1
    v_lshrrev_b32_e32 v0, 6, v40
    v_lshl_add_u32 v0, s71, 2, v0
    v_lshlrev_b32_e32 v0, 2, v0
    v_mov_b32_e32 v1, 1
    s_waitcnt lgkmcnt(0)
    global_store_dword v0, v1, s[4:5]
    s_waitcnt vmcnt(0)
    s_endpgm

    .org \name + 0x14ec + \shift
.Lbody\@:
#include "gemm_setup.inc"
    // Last byte of the success path at shift 64 must still precede 4 KiB.
    s_cmp_eq_u32 s19, 0x20000
    s_cbranch_scc0 .Lerror\@
    s_endpgm
    .size \name, .-\name
    .section .rodata,"a",@progbits
    .p2align 6
    .amdhsa_kernel \name
        .amdhsa_group_segment_fixed_size 0
        .amdhsa_private_segment_fixed_size 0
        .amdhsa_kernarg_size 112
        .amdhsa_user_sgpr_count 13
        .amdhsa_user_sgpr_kernarg_segment_ptr 1
        .amdhsa_user_sgpr_kernarg_preload_length 11
        .amdhsa_user_sgpr_kernarg_preload_offset 0
        .amdhsa_system_sgpr_workgroup_id_x 1
        .amdhsa_system_sgpr_workgroup_id_y 1
        .amdhsa_system_sgpr_workgroup_id_z 1
        .amdhsa_system_vgpr_workitem_id 0
        .amdhsa_next_free_vgpr 48
        .amdhsa_next_free_sgpr 72
        .amdhsa_accum_offset 44
        .amdhsa_reserve_vcc 1
        .amdhsa_float_denorm_mode_32 3
        .amdhsa_float_denorm_mode_16_64 3
        .amdhsa_dx10_clamp 1
        .amdhsa_ieee_mode 1
    .end_amdhsa_kernel
.endm

#define BODY(N) layout instruction_fetch_layout_##N, N
BODY(0)
BODY(64)
BODY(128)
BODY(256)
BODY(508)
BODY(512)
BODY(516)
BODY(768)

#define META(N) { .name: instruction_fetch_layout_##N, .symbol: instruction_fetch_layout_##N.kd, \
    .args: [ { .name: setup, .offset: 0, .size: 104, .value_kind: by_value }, \
             { .name: errors, .offset: 104, .size: 8, .value_kind: global_buffer, .address_space: global } ], \
    .kernarg_segment_size: 112, .kernarg_segment_align: 8, \
    .group_segment_fixed_size: 0, .private_segment_fixed_size: 0, \
    .sgpr_count: 78, .vgpr_count: 44, .agpr_count: 4, .wavefront_size: 64, \
    .max_flat_workgroup_size: 256, .uniform_work_group_size: 1 }

.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - META(0)
  - META(64)
  - META(128)
  - META(256)
  - META(508)
  - META(512)
  - META(516)
  - META(768)
...
.end_amdgpu_metadata
.section ".note.GNU-stack","",@progbits
