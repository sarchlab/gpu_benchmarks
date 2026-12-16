	.size SYMBOL, .-SYMBOL

	// Instruction-prefetch padding, as emitted by the gfx942 compiler.
	.p2alignl 6, 0xbf800000
	.fill 256, 4, 0xbf800000

	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel SYMBOL
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 280
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr VGPRS
		.amdhsa_accum_offset VGPRS
		.amdhsa_next_free_sgpr SGPRS
	.end_amdhsa_kernel

	.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: SYMBOL
    .symbol: SYMBOL.kd
    .args:
      - { .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .offset: 16, .size: 4, .value_kind: by_value }
      - { .offset: 20, .size: 4, .value_kind: by_value }
      - { .offset: 24, .size: 4, .value_kind: hidden_block_count_x }
      - { .offset: 28, .size: 4, .value_kind: hidden_block_count_y }
      - { .offset: 32, .size: 4, .value_kind: hidden_block_count_z }
      - { .offset: 36, .size: 2, .value_kind: hidden_group_size_x }
      - { .offset: 38, .size: 2, .value_kind: hidden_group_size_y }
      - { .offset: 40, .size: 2, .value_kind: hidden_group_size_z }
      - { .offset: 42, .size: 2, .value_kind: hidden_remainder_x }
      - { .offset: 44, .size: 2, .value_kind: hidden_remainder_y }
      - { .offset: 46, .size: 2, .value_kind: hidden_remainder_z }
      - { .offset: 64, .size: 8, .value_kind: hidden_global_offset_x }
      - { .offset: 72, .size: 8, .value_kind: hidden_global_offset_y }
      - { .offset: 80, .size: 8, .value_kind: hidden_global_offset_z }
      - { .offset: 88, .size: 2, .value_kind: hidden_grid_dims }
    .kernarg_segment_size: 280
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: SGPRS
    .vgpr_count: VGPRS
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 1024
    .uniform_work_group_size: 1
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
