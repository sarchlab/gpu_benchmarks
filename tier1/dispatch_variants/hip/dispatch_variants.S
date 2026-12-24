// Fixed gfx942 entry points. Keep the explicit arguments in the same order
// across controls (two device pointers followed by the side length).
.amdhsa_code_object_version 6

.macro entry name
    .text
    .p2align 8
    .globl \name
    .protected \name
    .type \name,@function
\name:
.endm

.macro finish name, bytes=280, ptr=1, xy=1, preload=0, sgprs=12, vgprs=2, accum=4, vcc=0
    s_endpgm
    .size \name, .-\name
    .section .rodata,"a",@progbits
    .p2align 6
    .amdhsa_kernel \name
        .amdhsa_group_segment_fixed_size 0
        .amdhsa_private_segment_fixed_size 0
        .amdhsa_kernarg_size \bytes
        .amdhsa_user_sgpr_count (2 * \ptr + \preload)
        .amdhsa_user_sgpr_kernarg_segment_ptr \ptr
        .amdhsa_user_sgpr_kernarg_preload_length \preload
        .amdhsa_user_sgpr_kernarg_preload_offset 0
        .amdhsa_system_sgpr_workgroup_id_x 1
        .amdhsa_system_sgpr_workgroup_id_y \xy
        .amdhsa_system_vgpr_workitem_id \xy
        .amdhsa_next_free_vgpr \vgprs
        .amdhsa_next_free_sgpr \sgprs
        .amdhsa_accum_offset \accum
        .amdhsa_reserve_vcc \vcc
        .amdhsa_float_denorm_mode_32 3
        .amdhsa_float_denorm_mode_16_64 3
        .amdhsa_dx10_clamp 1
        .amdhsa_ieee_mode 1
    .end_amdhsa_kernel
.endm

entry bare
finish bare, bytes=0, ptr=0, xy=0, sgprs=0, vgprs=1

entry unused_args
finish unused_args, bytes=20, xy=0, sgprs=0, vgprs=1

entry same_end
finish same_end

entry cp_end
    // No computation needs the values. Both the compatibility entry and
    // the preload entry at +256 must end without executing any padding.
    s_endpgm
    .rept 63
    s_nop 0
    .endr
finish cp_end, preload=5

entry one_read
    s_load_dword s4, s[0:1], 0x10
    s_waitcnt lgkmcnt(0)
finish one_read

entry arg_only
    s_load_dword s5, s[0:1], 0x24   // packed group sizes
    s_load_dword s4, s[0:1], 0x10   // side length
    s_load_dwordx4 s[8:11], s[0:1], 0  // both pointers
    s_waitcnt lgkmcnt(0)
finish arg_only

// Pin the gfx942 body of tier2/shoc_stencil2d (ROCm 10.2, hipcc -O3).
// Keep the original instruction order, including interleaved SMEM and ALU.
entry stencil2d_kernel
    s_load_dword s5, s[0:1], 0x24
    s_load_dword s4, s[0:1], 0x10
    v_bfe_u32 v1, v0, 10, 10
    v_and_b32_e32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshr_b32 s6, s5, 16
    s_mul_i32 s3, s3, s6
    v_add_u32_e32 v1, s3, v1
    s_and_b32 s3, s5, 0xffff
    s_mul_i32 s2, s2, s3
    v_add_u32_e32 v2, 1, v1
    v_add3_u32 v0, s2, v0, 1
    s_add_i32 s2, s4, -1
    v_max_i32_e32 v3, v2, v0
    v_cmp_gt_i32_e32 vcc, s2, v3
    s_and_saveexec_b64 s[2:3], vcc
    s_cbranch_execz .Lstencil_done
    s_load_dwordx4 s[0:3], s[0:1], 0x0
    v_mad_u64_u32 v[2:3], s[6:7], v2, s4, v[0:1]
    v_ashrrev_i32_e32 v3, 31, v2
    v_mad_u64_u32 v[0:1], s[6:7], v1, s4, v[0:1]
    v_lshlrev_b64 v[8:9], 2, v[2:3]
    s_waitcnt lgkmcnt(0)
    v_lshl_add_u64 v[10:11], s[0:1], 0, v[8:9]
    v_ashrrev_i32_e32 v1, 31, v0
    s_ashr_i32 s5, s4, 31
    v_lshl_add_u64 v[12:13], v[0:1], 2, s[0:1]
    global_load_dwordx3 v[0:2], v[10:11], off offset:-4
    global_load_dwordx3 v[4:6], v[12:13], off offset:-4
    v_lshl_add_u64 v[10:11], s[4:5], 2, v[10:11]
    global_load_dwordx3 v[12:14], v[10:11], off offset:-4
    s_mov_b32 s0, 0x3dcccccd
    s_mov_b32 s1, 0x3ccccccd
    s_waitcnt vmcnt(2)
    v_mov_b32_e32 v10, v0
    s_waitcnt vmcnt(1)
    v_mov_b32_e32 v7, v6
    s_waitcnt vmcnt(0)
    v_mov_b32_e32 v6, v13
    v_mov_b32_e32 v11, v12
    v_pk_add_f32 v[4:5], v[4:5], v[6:7] op_sel:[1,0] op_sel_hi:[0,1]
    v_mov_b32_e32 v3, v14
    v_pk_add_f32 v[4:5], v[4:5], v[10:11]
    s_nop 0
    v_pk_add_f32 v[2:3], v[4:5], v[2:3]
    s_nop 0
    v_pk_mul_f32 v[2:3], v[2:3], s[0:1]
    s_nop 0
    v_fmamk_f32 v0, v1, 0x3f000000, v2
    v_add_f32_e32 v2, v0, v3
    v_lshl_add_u64 v[0:1], s[2:3], 0, v[8:9]
    global_store_dword v[0:1], v2, off
.Lstencil_done:
finish stencil2d_kernel, sgprs=8, vgprs=15, accum=16, vcc=1

#define EXPLICIT \
    { .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }, \
    { .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }, \
    { .offset: 16, .size: 4, .value_kind: by_value }
#define FULL EXPLICIT, \
    { .offset: 24, .size: 4, .value_kind: hidden_block_count_x }, \
    { .offset: 28, .size: 4, .value_kind: hidden_block_count_y }, \
    { .offset: 32, .size: 4, .value_kind: hidden_block_count_z }, \
    { .offset: 36, .size: 2, .value_kind: hidden_group_size_x }, \
    { .offset: 38, .size: 2, .value_kind: hidden_group_size_y }, \
    { .offset: 40, .size: 2, .value_kind: hidden_group_size_z }, \
    { .offset: 42, .size: 2, .value_kind: hidden_remainder_x }, \
    { .offset: 44, .size: 2, .value_kind: hidden_remainder_y }, \
    { .offset: 46, .size: 2, .value_kind: hidden_remainder_z }, \
    { .offset: 64, .size: 8, .value_kind: hidden_global_offset_x }, \
    { .offset: 72, .size: 8, .value_kind: hidden_global_offset_y }, \
    { .offset: 80, .size: 8, .value_kind: hidden_global_offset_z }, \
    { .offset: 88, .size: 2, .value_kind: hidden_grid_dims }
#define META(NAME, BYTES, S, V, ARGS) { .name: NAME, .symbol: NAME.kd, .args: [ ARGS ], \
    .kernarg_segment_size: BYTES, .kernarg_segment_align: 8, \
    .group_segment_fixed_size: 0, .private_segment_fixed_size: 0, \
    .sgpr_count: S, .vgpr_count: V, .agpr_count: 0, .wavefront_size: 64, \
    .max_flat_workgroup_size: 1024, .uniform_work_group_size: 1 }

.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - META(bare, 0, 0, 0, )
  - META(unused_args, 20, 0, 0, EXPLICIT)
  - META(same_end, 280, 12, 2, FULL)
  - META(cp_end, 280, 12, 2, FULL)
  - META(one_read, 280, 12, 2, FULL)
  - META(arg_only, 280, 12, 2, FULL)
  - META(stencil2d_kernel, 280, 14, 15, FULL)
...
.end_amdgpu_metadata
.section ".note.GNU-stack","",@progbits
