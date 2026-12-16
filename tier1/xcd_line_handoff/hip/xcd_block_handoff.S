	.amdhsa_code_object_version 6
#ifdef DIAGNOSTIC
#define ARGS 40
#define NAME(x) x##_diag
#else
#define ARGS 32
#define NAME(x) x
#endif
	// One row = 64 lanes x 16 bytes. Width is selected once, before the
	// first payload instruction. Hold the entire chunk until all reads end.
	.macro body rows, op
	.if \rows == 8
	v_add_u32 v3, 4096, v1
	.endif
	.ifnc \op,write
	.set r, 0
	.rept \rows
	global_load_dwordx4 v[4+r:7+r], v[1+r/16*2], s[4:5] offset:(r%16*256)
	.set r, r+4
	.endr
	s_waitcnt vmcnt(0)
	.endif
	.ifc \op,read
	.set r, 5
	.rept (4*\rows-1)
	v_add_u32 v4, v4, v[r]
	.set r, r+1
	.endr
	s_lshl_b32 s10, s2, 6
	v_add_u32 v2, s10, v0
	v_lshlrev_b32 v2, 2, v2
	global_store_dword v2, v4, s[6:7]
	.else
	.ifc \op,write
	v_lshrrev_b32 v2, 2, v1
	v_add_u32 v2, s11, v2
	.endif
	.set r, 0
	.rept \rows
	.rept 4
	.ifc \op,write
	v_add_u32 v[4+r], (r/4*256+r%4), v2
	.else
	v_add_u32 v[4+r], s11, v[4+r]
	.endif
	.set r, r+1
	.endr
	global_store_dwordx4 v[1+(r-4)/16*2], v[r:r+3], s[4:5] offset:((r-4)%16*256)
	.endr
	.endif
	.endm

	.macro dispatch name, op, producer
	.text
	.protected \name
	.globl \name
	.p2align 8
	.type \name,@function
\name:
	s_load_dwordx4 s[4:7], s[0:1], 0  // data, sums
	s_load_dwordx4 s[8:11], s[0:1], 16 // blocks, rotation, shift, reserved
#ifdef DIAGNOSTIC
	s_load_dwordx2 s[12:13], s[0:1], 32
	s_getreg_b32 s14, hwreg(HW_REG_XCC_ID)
#endif
	v_lshlrev_b32 v1, 4, v0
	s_waitcnt lgkmcnt(0)
	.if \producer
	s_mov_b32 s9, s2
	s_mov_b32 s11, 1
	.else
	// rotation < blocks, including non-power-of-two grids.
	s_add_u32 s9, s9, s2
	s_sub_u32 s8, s9, s8
	s_cselect_b32 s9, s9, s8   // borrow selects unwrapped index
	// Encode the originating workgroup in the consumer's write result.
	s_add_u32 s11, s2, 3
	.endif
	s_lshl_b32 s9, s9, s10
	v_add_u32 v1, s9, v1
	s_cmp_eq_u32 s10, 12
	s_cbranch_scc0 .Llarge\@
	body 4, \op
	s_branch .Lend\@
.Llarge\@:
	body 8, \op
.Lend\@:
#ifdef DIAGNOSTIC
	s_mov_b64 exec, 1
	s_lshl_b32 s9, s2, 2
	v_mov_b32 v3, s9
	v_mov_b32 v4, s14
	global_store_dword v3, v4, s[12:13]
#endif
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
		.amdhsa_kernarg_size ARGS
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 36
		.amdhsa_accum_offset 36
		.amdhsa_next_free_sgpr 16
	.end_amdhsa_kernel
	.endm

	dispatch NAME(xcd_block_producer_write), write, 1
	dispatch NAME(xcd_block_producer_read_write), read_write, 1
	dispatch NAME(xcd_block_consumer_read), read, 0
	dispatch NAME(xcd_block_consumer_write), write, 0
	dispatch NAME(xcd_block_consumer_read_write), read_write, 0

	.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: NAME(xcd_block_producer_write)
    .symbol: NAME(xcd_block_producer_write).kd
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: sums, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: blocks, .offset: 16, .size: 4, .value_kind: by_value }
      - { .name: rotation, .offset: 20, .size: 4, .value_kind: by_value }
      - { .name: shift, .offset: 24, .size: 4, .value_kind: by_value }
      - { .name: reserved, .offset: 28, .size: 4, .value_kind: by_value }
#ifdef DIAGNOSTIC
      - { .name: placement, .offset: 32, .size: 8, .value_kind: global_buffer, .address_space: global }
#endif
    .kernarg_segment_size: ARGS
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .vgpr_count: 36
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
  - .name: NAME(xcd_block_producer_read_write)
    .symbol: NAME(xcd_block_producer_read_write).kd
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: sums, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: blocks, .offset: 16, .size: 4, .value_kind: by_value }
      - { .name: rotation, .offset: 20, .size: 4, .value_kind: by_value }
      - { .name: shift, .offset: 24, .size: 4, .value_kind: by_value }
      - { .name: reserved, .offset: 28, .size: 4, .value_kind: by_value }
#ifdef DIAGNOSTIC
      - { .name: placement, .offset: 32, .size: 8, .value_kind: global_buffer, .address_space: global }
#endif
    .kernarg_segment_size: ARGS
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .vgpr_count: 36
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
  - .name: NAME(xcd_block_consumer_read)
    .symbol: NAME(xcd_block_consumer_read).kd
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: sums, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: blocks, .offset: 16, .size: 4, .value_kind: by_value }
      - { .name: rotation, .offset: 20, .size: 4, .value_kind: by_value }
      - { .name: shift, .offset: 24, .size: 4, .value_kind: by_value }
      - { .name: reserved, .offset: 28, .size: 4, .value_kind: by_value }
#ifdef DIAGNOSTIC
      - { .name: placement, .offset: 32, .size: 8, .value_kind: global_buffer, .address_space: global }
#endif
    .kernarg_segment_size: ARGS
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .vgpr_count: 36
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
  - .name: NAME(xcd_block_consumer_write)
    .symbol: NAME(xcd_block_consumer_write).kd
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: sums, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: blocks, .offset: 16, .size: 4, .value_kind: by_value }
      - { .name: rotation, .offset: 20, .size: 4, .value_kind: by_value }
      - { .name: shift, .offset: 24, .size: 4, .value_kind: by_value }
      - { .name: reserved, .offset: 28, .size: 4, .value_kind: by_value }
#ifdef DIAGNOSTIC
      - { .name: placement, .offset: 32, .size: 8, .value_kind: global_buffer, .address_space: global }
#endif
    .kernarg_segment_size: ARGS
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .vgpr_count: 36
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
  - .name: NAME(xcd_block_consumer_read_write)
    .symbol: NAME(xcd_block_consumer_read_write).kd
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: sums, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: blocks, .offset: 16, .size: 4, .value_kind: by_value }
      - { .name: rotation, .offset: 20, .size: 4, .value_kind: by_value }
      - { .name: shift, .offset: 24, .size: 4, .value_kind: by_value }
      - { .name: reserved, .offset: 28, .size: 4, .value_kind: by_value }
#ifdef DIAGNOSTIC
      - { .name: placement, .offset: 32, .size: 8, .value_kind: global_buffer, .address_space: global }
#endif
    .kernarg_segment_size: ARGS
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .vgpr_count: 36
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
