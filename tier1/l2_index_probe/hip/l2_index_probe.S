	.amdhsa_code_object_version 6
	.text
	.protected l2_index_probe
	.globl l2_index_probe
	.p2align 8
	.type l2_index_probe,@function
l2_index_probe:
	s_load_dwordx4 s[4:7], s[0:1], 0
	s_load_dwordx2 s[8:9], s[0:1], 16
	v_mov_b32 v0, 0
	v_mov_b32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_mov_b32 v2, s9
.Lnext:
	global_load_dword v2, v2, s[4:5] nt
	s_waitcnt vmcnt(0)
	v_add_u32 v3, v2, v3
	s_sub_u32 s8, s8, 1
	s_cmp_lg_u32 s8, 0
	s_cbranch_scc1 .Lnext
	global_store_dwordx2 v0, v[2:3], s[6:7]
	s_waitcnt vmcnt(0)
	s_endpgm
	.size l2_index_probe, .-l2_index_probe
	.p2alignl 6, 0xbf800000
	.fill 256, 4, 0xbf800000

	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel l2_index_probe
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 24
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 4
		.amdhsa_accum_offset 4
		.amdhsa_next_free_sgpr 10
	.end_amdhsa_kernel
	.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: l2_index_probe
    .symbol: l2_index_probe.kd
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: result, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: steps, .offset: 16, .size: 4, .value_kind: by_value }
      - { .name: start, .offset: 20, .size: 4, .value_kind: by_value }
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 10
    .vgpr_count: 4
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 1
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
