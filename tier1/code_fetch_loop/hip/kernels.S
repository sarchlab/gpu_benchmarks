#include "instruction_counts.h"

	.amdhsa_code_object_version 5

// Each entry is 256 B before its first add. Jump over the padding in the
// preheader. getpc returns the address of the instruction immediately after it.
.macro probe name, offset, n
	.text
	.p2align 12
	.space (\offset - 256)
	.globl \name
	.protected \name
	.type \name,@function
\name:
	s_load_dwordx2 s[4:5], s[0:1], 0  // output base
	s_load_dword s2, s[0:1], 8        // iterations
	v_lshlrev_b32_e32 v8, 2, v0       // preserve each lane's output byte offset
	.irp dst, v1,v2,v3,v4,v5,v6,v7
		v_mov_b32_e32 \dst, v0
	.endr
	s_waitcnt lgkmcnt(0)
	s_branch .Lgetpc_\name
	.fill (252 - (. - \name)) / 4, 4, 0xbf800000
.Lgetpc_\name:
	s_getpc_b64 s[6:7]
	.rept \n / 8
		.irp dst, v0,v1,v2,v3,v4,v5,v6,v7
			v_add_u32_e32 \dst, 1, \dst
		.endr
	.endr
	.irp reg, 0,1,2,3,4,5,6,7
		.if \reg < (\n % 8)
			v_add_u32_e32 v[\reg], 1, v[\reg]
		.endif
	.endr
	s_sub_u32 s2, s2, 1
	s_cmp_lg_u32 s2, 0
	s_cbranch_scc0 .Ldone_\name
	s_setpc_b64 s[6:7]
.Ldone_\name:
	global_store_dword v8, v0, s[4:5]
	s_waitcnt vmcnt(0)
	s_endpgm
	.size \name, .-\name

	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel \name
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 16
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 9
		.amdhsa_next_free_sgpr 8
		.amdhsa_accum_offset 12
	.end_amdhsa_kernel
.endm

#define ASM_COUNT(N) , N
	.irp n LOOP_COUNTS(ASM_COUNT)
		probe ifetch_loop_e00_n\n, 0xe00, \n
		probe ifetch_loop_c00_n\n, 0xc00, \n
		probe ifetch_loop_a00_n\n, 0xa00, \n
	.endr
	.text
	.fill 256, 4, 0xbf800000

#define META(NAME) { .name: NAME, .symbol: NAME.kd, .args: [ { .name: out, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }, { .name: iterations, .offset: 8, .size: 4, .value_kind: by_value } ], .kernarg_segment_size: 16, .kernarg_segment_align: 8, .group_segment_fixed_size: 0, .private_segment_fixed_size: 0, .sgpr_count: 8, .vgpr_count: 9, .sgpr_spill_count: 0, .vgpr_spill_count: 0, .max_flat_workgroup_size: 64, .wavefront_size: 64 }
#define METADATA(N) META(ifetch_loop_e00_n##N), META(ifetch_loop_c00_n##N), META(ifetch_loop_a00_n##N),
	.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels: [ LOOP_COUNTS(METADATA) ]
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
