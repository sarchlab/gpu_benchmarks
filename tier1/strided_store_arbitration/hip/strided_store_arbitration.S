	.amdhsa_code_object_version 6
	.text
	.protected strided_store_arbitration
	.globl strided_store_arbitration
	.p2align 8
	.type strided_store_arbitration,@function
strided_store_arbitration:
	// s[0:1] kernarg, s2 group ID, v0 local work-item ID.
	s_load_dwordx4 s[4:7], s[0:1], 0
	s_load_dwordx4 s[8:11], s[0:1], 16
	s_load_dword s12, s[0:1], 32
	v_and_b32 v1, 63, v0
	v_lshrrev_b32 v4, 6, v0
	s_waitcnt lgkmcnt(0)
	// v4 = global wave ID. Each wave has a disjoint 128 KiB region.
	s_mul_i32 s13, s2, s9
	v_add_u32 v4, s13, v4
	// Offset = wave * 128 KiB + ((wave * delta + group * shift) % 8) * 128 + lane * stride.
	v_mul_lo_u32 v2, s7, v4
	s_mul_i32 s13, s2, s12
	v_add_u32 v2, s13, v2
	v_and_b32 v2, 7, v2
	v_lshlrev_b32 v2, 7, v2
	v_lshlrev_b32 v3, 17, v4
	v_add_u32 v2, v2, v3
	v_mul_lo_u32 v3, s6, v1
	v_add_u32 v2, v2, v3
	v_lshlrev_b32 v1, 16, v1
	// Keep the complete hardware IDs with each wave, outside the loop.
	s_getreg_b32 s18, hwreg(HW_REG_HW_ID)
	s_getreg_b32 s19, hwreg(HW_REG_XCC_ID)
	// The 8-byte clock read and 4-byte wait end at the loop boundary.
	.p2alignl 6, 0xbf800000
	.fill 13, 4, 0xbf800000
	s_memrealtime s[14:15]
	s_waitcnt lgkmcnt(0)
.Lwrite:
	global_store_dword v2, v1, s[4:5]
	s_sub_u32 s8, s8, 1
	s_cmp_lg_u32 s8, 0
	s_waitcnt vmcnt(0)
	v_add_u32 v1, 1, v1
	s_cbranch_scc1 .Lwrite

	s_memrealtime s[16:17]
	s_waitcnt lgkmcnt(0)
	// Lane zero writes a 32-byte trace slot for this wave.
	s_mov_b64 exec, 1
	v_lshlrev_b32 v4, 5, v4
	v_mov_b32 v8, s14
	v_mov_b32 v9, s15
	v_mov_b32 v10, s16
	v_mov_b32 v11, s17
	global_store_dwordx4 v4, v[8:11], s[10:11]
	v_mov_b32 v8, s18
	v_mov_b32 v9, s19
	global_store_dwordx2 v4, v[8:9], s[10:11] offset:16
	s_waitcnt vmcnt(0)

	s_endpgm
	.size strided_store_arbitration, .-strided_store_arbitration

	// Instruction-prefetch padding, as emitted by the gfx942 compiler.
	.p2alignl 6, 0xbf800000
	.fill 256, 4, 0xbf800000

	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel strided_store_arbitration
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 40
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 12
		.amdhsa_accum_offset 12
		.amdhsa_next_free_sgpr 24
	.end_amdhsa_kernel

	.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: strided_store_arbitration
    .symbol: strided_store_arbitration.kd
    .args:
      - { .name: base, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: stride, .offset: 8, .size: 4, .value_kind: by_value }
      - { .name: delta, .offset: 12, .size: 4, .value_kind: by_value }
      - { .name: rounds, .offset: 16, .size: 4, .value_kind: by_value }
      - { .name: waves_per_group, .offset: 20, .size: 4, .value_kind: by_value }
      - { .name: timestamps, .offset: 24, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: shift, .offset: 32, .size: 4, .value_kind: by_value }
    .kernarg_segment_size: 40
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 24
    .vgpr_count: 12
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 1024
    .uniform_work_group_size: 1
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
