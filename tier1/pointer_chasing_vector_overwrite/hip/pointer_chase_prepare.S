// One work-item writes one aligned 128-byte node. A null successor table
// selects the cache-pressure fill, with the same stores to a separate buffer.
	.amdhsa_code_object_version 6
	.text
	.protected pointer_chase_prepare
	.globl pointer_chase_prepare
	.p2align 8
	.type pointer_chase_prepare,@function
pointer_chase_prepare:
	s_load_dwordx4 s[4:7], s[0:1], 0
	s_lshl_b32 s8, s2, 8
	v_add_u32 v0, s8, v0
	v_mov_b32 v4, 0
	v_mov_b32 v5, 0
	v_mov_b32 v6, 0
	v_mov_b32 v7, 0
	s_waitcnt lgkmcnt(0)
	s_or_b32 s8, s6, s7
	s_cbranch_scc0 .Lwrite
	v_lshlrev_b32 v1, 2, v0
	global_load_dword v4, v1, s[6:7]
	s_waitcnt vmcnt(0)
.Lwrite:
	v_lshlrev_b32 v0, 7, v0
	global_store_dwordx4 v0, v[4:7], s[4:5]
	v_mov_b32 v4, 0
	.irp offset,16,32,48,64,80,96,112
	global_store_dwordx4 v0, v[4:7], s[4:5] offset:\offset
	.endr
	s_waitcnt vmcnt(0)
	s_endpgm
	.size pointer_chase_prepare, .-pointer_chase_prepare
	.p2alignl 6, 0xbf800000
	.fill 256, 4, 0xbf800000

	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel pointer_chase_prepare
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 16
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 8
		.amdhsa_accum_offset 8
		.amdhsa_next_free_sgpr 9
	.end_amdhsa_kernel
	.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: pointer_chase_prepare
    .symbol: pointer_chase_prepare.kd
    .args:
      - { .name: dst, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: successors, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
    .kernarg_segment_size: 16
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 9
    .vgpr_count: 8
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 256
    .uniform_work_group_size: 1
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
