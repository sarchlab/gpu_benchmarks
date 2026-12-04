/* One wave issues K temporal dword loads or stores, drains vmcnt and repeats.
 * s9 = set pitch (0 for repeated addresses, 8192 for disjoint sets).
 * Each set is 64 lanes × 128 B; the 64-set ring occupies 2^19 bytes.
 * Group phase selects address registers, even when a group straddles set 63. */
.amdhsa_code_object_version 6

.macro group_kernel op, k
    .text
    .p2align 8
    .globl vmem_\op\()_k\k
    .protected vmem_\op\()_k\k
    .type vmem_\op\()_k\k,@function
vmem_\op\()_k\k:
    s_load_dwordx4 s[4:7], s[0:1], 0  // data and readback buffer pointers
    s_load_dwordx2 s[8:9], s[0:1], 16 // N groups and set pitch in bytes
    v_lshlrev_b32 v4, 7, v0           // lane's byte offset in first set
    s_waitcnt lgkmcnt(0)
    .set slot, 1
    .rept 63
    v_add_u32 v[4+slot], s9, v[3+slot]
    .set slot, slot+1
    .endr
    .ifc \op,store
    v_mov_b32 v1, v0                  // first store value is lane ID
    .endif

    // The start set returns to zero after 64 / gcd(K,64) groups. Encode
    // each phase's address registers statically to keep all K VMEMs adjacent.
    .set phases, 64 / (\k & -\k)
    .set phase, 0
.Lgroup_\op\k:
    .rept phases
    .set slot, 0
    .rept \k
    .set addr, 4 + ((phase * \k + slot) % 64)
    .ifc \op,load
    global_load_dword v[68+slot], v[addr], s[4:5]
    .else
    global_store_dword v[addr], v1, s[4:5]
    .endif
    .set slot, slot+1
    .endr
    s_waitcnt vmcnt(0)
    .ifc \op,store
    v_add_u32 v1, 64, v1              // distinct value for each drained group
    .endif
    s_sub_u32 s8, s8, 1
    s_cmp_lg_u32 s8, 0
    .set phase, phase+1
    .if phase < phases
    s_cbranch_scc1 1f
    s_branch .Ldone_\op\k
1:
    .else
    s_cbranch_scc1 .Lgroup_\op\k
    .endif
    .endr
.Ldone_\op\k:
    .ifc \op,load
    // Export every final destination once, outside the group loop.
    s_mov_b32 s10, (4*\k)
    v_mul_lo_u32 v1, s10, v0
    .set slot, 0
    .rept \k
    global_store_dword v1, v[68+slot], s[6:7] offset:(4*slot)
    .set slot, slot+1
    .endr
    s_waitcnt vmcnt(0)
    .endif
    s_endpgm
    .size vmem_\op\()_k\k, .-vmem_\op\()_k\k
    .section .rodata,"a",@progbits
    .p2align 6
    .amdhsa_kernel vmem_\op\()_k\k
        .amdhsa_group_segment_fixed_size 0
        .amdhsa_private_segment_fixed_size 0
        .amdhsa_kernarg_size 280
        .amdhsa_user_sgpr_kernarg_segment_ptr 1
        .amdhsa_system_vgpr_workitem_id 0
        .amdhsa_next_free_vgpr 132
        .amdhsa_accum_offset 132
        .amdhsa_next_free_sgpr 14
    .end_amdhsa_kernel
.endm

.irp k,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,64
    group_kernel load, \k
    group_kernel store, \k
.endr
.text
.p2alignl 6, 0xbf800000
.fill 256, 4, 0xbf800000

#define META(NAME) { .name: NAME, .symbol: NAME.kd, .args: [ \
  { .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }, \
  { .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }, \
  { .offset: 16, .size: 4, .value_kind: by_value }, \
  { .offset: 20, .size: 4, .value_kind: by_value }, \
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
  { .offset: 88, .size: 2, .value_kind: hidden_grid_dims } ], \
  .kernarg_segment_size: 280, .kernarg_segment_align: 8, \
  .group_segment_fixed_size: 0, .private_segment_fixed_size: 0, \
  .sgpr_count: 14, .vgpr_count: 132, .agpr_count: 0, .wavefront_size: 64, \
  .max_flat_workgroup_size: 64, .uniform_work_group_size: 1 }
#define PAIR(K) META(vmem_load_k##K), META(vmem_store_k##K)
.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels: [ PAIR(1), PAIR(2), PAIR(3), PAIR(4), PAIR(5), PAIR(6), PAIR(7), PAIR(8), PAIR(9), PAIR(10), PAIR(11), PAIR(12), PAIR(13), PAIR(14), PAIR(15), PAIR(16), PAIR(32), PAIR(64) ]
...
.end_amdgpu_metadata
.section ".note.GNU-stack","",@progbits
