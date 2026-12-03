// gfx942: exactly N four-byte instructions including s_endpgm. At a given
// length only the placement varies. Padding before each symbol never executes.
#include "instruction_counts.h"
	.amdhsa_code_object_version 5

.macro probe name, offset, count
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
	.rept (\count - 8) / 8
		.irp dst, v0,v1,v2,v3,v4,v5,v6,v7
			v_add_u32_e32 \dst, 1, \dst
		.endr
	.endr
	.irp reg, 0,1,2,3,4,5,6,7
		.if \reg < ((\count - 8) % 8)
			v_add_u32_e32 v[\reg], 1, v[\reg]
		.endif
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

#define ASM_COUNT(N) , N
	.irp n IFETCH_COUNTS(ASM_COUNT)
		probe ifetch_e00_n\n, 0xe00, \n
		probe ifetch_c00_n\n, 0xc00, \n
		probe ifetch_a00_n\n, 0xa00, \n
	.endr
	.text
	.fill 256, 4, 0xbf800000 // safe lookahead after the last s_endpgm

#define META(NAME) { .name: NAME, .symbol: NAME.kd, .args: [], .kernarg_segment_size: 0, .kernarg_segment_align: 4, .group_segment_fixed_size: 0, .private_segment_fixed_size: 0, .sgpr_count: 0, .vgpr_count: 8, .sgpr_spill_count: 0, .vgpr_spill_count: 0, .max_flat_workgroup_size: 64, .wavefront_size: 64 }
#define METADATA(N) META(ifetch_e00_n##N), META(ifetch_c00_n##N), META(ifetch_a00_n##N),
	.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels: [ IFETCH_COUNTS(METADATA) ]
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
