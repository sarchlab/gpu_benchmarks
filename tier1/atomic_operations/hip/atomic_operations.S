// One native gfx942 atomic per active lane and iteration (CAS also reads by
// atomic add of zero). In particular, no compiler wave aggregation at stride 0.
	.amdhsa_code_object_version 6
	.macro measure name, operation, operand, ret, fp=0, cas=0
	.text
	.protected \name
	.globl \name
	.p2align 8
	.type \name,@function
\name:
	s_load_dwordx4 s[4:7], s[0:1], 0   // counters and per-thread result pointers
	s_load_dwordx2 s[8:9], s[0:1], 16  // attempts, byte stride
	s_load_dword s10, s[0:1], 24       // log2(blocks per sharing group)
	v_mov_b32 v2, \operand
	v_mov_b32 v4, 0
	s_waitcnt lgkmcnt(0)
	s_lshr_b32 s11, s2, s10
	s_lshl_b32 s11, s11, 8             // 256 threads per block
	v_add_u32 v1, s11, v0
	v_mul_lo_u32 v1, s9, v1            // counter offset; zero for shared
.Lloop_\name:
	.if \cas
	global_atomic_add v3, v1, v2, s[4:5] sc0
	s_waitcnt vmcnt(0)
	v_add_u32 v6, 1, v3
	v_mov_b32 v7, v3
	global_atomic_cmpswap v5, v1, v[6:7], s[4:5] sc0
	s_waitcnt vmcnt(0)
	v_cmp_eq_u32 vcc, v3, v5
	v_cndmask_b32 v5, 0, 1, vcc
	.elseif \ret
	\operation v5, v1, v2, s[4:5] sc0
	s_waitcnt vmcnt(0)
	.if \fp
	v_cvt_u32_f32 v5, v5
	.endif
	.else
	\operation v1, v2, s[4:5]
	.endif
	.if \ret
	v_add_u32 v4, v5, v4
	.endif
	s_sub_u32 s8, s8, 1
	s_cmp_lg_u32 s8, 0
	s_cbranch_scc1 .Lloop_\name
	.if \ret
	s_lshl_b32 s2, s2, 8
	v_add_u32 v0, s2, v0
	v_lshlrev_b32 v0, 2, v0
	global_store_dword v0, v4, s[6:7]
	.endif
	s_waitcnt vmcnt(0)
	s_endpgm
	.size \name, .-\name
	.p2alignl 6, 0xbf800000
	.fill 256, 4, 0xbf800000
	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel \name
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 8
		.amdhsa_accum_offset 8
		.amdhsa_next_free_sgpr 12
	.end_amdhsa_kernel
	.endm

	measure atomic_add_u32,     global_atomic_add,     1, 0
	measure atomic_add_u32_ret, global_atomic_add,     1, 1
	measure atomic_add_f32,     global_atomic_add_f32, 1.0, 0, 1
	measure atomic_add_f32_ret, global_atomic_add_f32, 1.0, 1, 1
	measure atomic_min_u32,     global_atomic_umin,    0, 0
	measure atomic_min_u32_ret, global_atomic_umin,    0, 1
	measure atomic_cas_u32_ret, global_atomic_cmpswap, 0, 1, 0, 1

#define PTR(off) { .offset: off, .size: 8, .value_kind: global_buffer, .address_space: global }
#define VAL(off) { .offset: off, .size: 4, .value_kind: by_value }
#define H(off, sz, kind) { .offset: off, .size: sz, .value_kind: hidden_##kind }
#define META(kernel) { .name: kernel, .symbol: kernel.kd, \
    .args: [ PTR(0), PTR(8), VAL(16), VAL(20), VAL(24), \
       H(32,4,block_count_x), H(36,4,block_count_y), H(40,4,block_count_z), \
       H(44,2,group_size_x), H(46,2,group_size_y), H(48,2,group_size_z), \
       H(50,2,remainder_x), H(52,2,remainder_y), H(54,2,remainder_z), \
       H(72,8,global_offset_x), H(80,8,global_offset_y), H(88,8,global_offset_z), H(96,2,grid_dims) ], \
    .kernarg_segment_size: 288, .kernarg_segment_align: 8, .group_segment_fixed_size: 0, \
    .private_segment_fixed_size: 0, .sgpr_count: 12, .vgpr_count: 8, .agpr_count: 0, \
    .wavefront_size: 64, .max_flat_workgroup_size: 256, .uniform_work_group_size: 1 }

	.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels: [ META(atomic_add_u32), META(atomic_add_u32_ret),
  META(atomic_add_f32), META(atomic_add_f32_ret), META(atomic_min_u32),
  META(atomic_min_u32_ret), META(atomic_cas_u32_ret) ]
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
