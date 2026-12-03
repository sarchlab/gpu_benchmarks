// gfx942: 512 four-byte instructions including s_endpgm. Only the low bits
// of the entry PC vary. Padding is outside the symbols and is never executed.
	.amdhsa_code_object_version 5

.macro probe name, offset
	.text
	.p2align 12
	.space \offset
	.globl \name
	.protected \name
	.type \name,@function
\name:
	// v0 holds the x work-item ID. Initialize seven more independent chains.
	.irp dst, v1,v2,v3,v4,v5,v6,v7
		v_mov_b32_e32 \dst, v0
	.endr
	.rept 63
		.irp dst, v0,v1,v2,v3,v4,v5,v6,v7
			v_add_u32_e32 \dst, 1, \dst
		.endr
	.endr
	s_endpgm
	.size \name, .-\name

	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel \name
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 8
		.amdhsa_next_free_sgpr 0
		.amdhsa_accum_offset 8
	.end_amdhsa_kernel
.endm

	probe ifetch_400, 0x400
	probe ifetch_c00, 0xc00
	probe ifetch_e00, 0xe00
	.text
	.fill 256, 4, 0xbf800000 // safe lookahead after the last s_endpgm

#define META(NAME) { .name: NAME, .symbol: NAME.kd, .args: [], .kernarg_segment_size: 0, .kernarg_segment_align: 4, .group_segment_fixed_size: 0, .private_segment_fixed_size: 0, .sgpr_count: 0, .vgpr_count: 8, .sgpr_spill_count: 0, .vgpr_spill_count: 0, .max_flat_workgroup_size: 64, .wavefront_size: 64 }
	.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels: [ META(ifetch_400), META(ifetch_c00), META(ifetch_e00) ]
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
