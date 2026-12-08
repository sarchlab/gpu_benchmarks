	.amdhsa_code_object_version 6
#ifdef DIAGNOSTIC
#define PRODUCER xcd_line_producer_diag
#define PRODUCER_KD xcd_line_producer_diag.kd
#define PRODUCER_BYTES 24
#else
#define PRODUCER xcd_line_producer
#define PRODUCER_KD xcd_line_producer.kd
#define PRODUCER_BYTES 16
#endif

	.macro entry name
	.text
	.protected \name
	.globl \name
	.p2align 8
	.type \name,@function
\name:
	.endm

	.macro finish name, size
	s_endpgm
	.size \name, .-\name
	.p2alignl 6, 0xbf800000
	.fill 256, 4, 0xbf800000
	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel \name
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size \size
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 8
		.amdhsa_accum_offset 8
		.amdhsa_next_free_sgpr 16
	.end_amdhsa_kernel
	.endm

	// Every quarter instruction stores eight contiguous dwords on each of
	// eight physical lines. K permutes only which WG owns the quarter.
	.macro quarter q
	s_add_u32 s9, s2, \q
	s_and_b32 s9, s9, s7
	s_or_b32 s9, s9, s8
	s_lshl_b32 s9, s9, 8         // eight lines x 32 dwords
	s_add_u32 s9, s9, (\q * 8)
	v_add_u32 v3, s9, v2          // absolute dword index
	v_xor_b32 v4, 0x9e3779b9, v3
	v_lshlrev_b32 v3, 2, v3
	global_store_dword v3, v4, s[4:5]
	.endm

	entry PRODUCER
	s_load_dwordx4 s[4:7], s[0:1], 0 // buffer, tiles, K-1
#ifdef DIAGNOSTIC
	s_load_dwordx2 s[12:13], s[0:1], 16
	s_getreg_b32 s14, hwreg(HW_REG_HW_ID)
	s_getreg_b32 s15, hwreg(HW_REG_XCC_ID)
#endif
	v_lshrrev_b32 v1, 3, v0       // line among eight
	v_lshlrev_b32 v1, 5, v1
	v_and_b32 v2, 7, v0
	v_add_u32 v2, v1, v2          // dword within the eight-line footprint
	s_waitcnt lgkmcnt(0)
	s_andn2_b32 s8, s2, s7
.Lproduce:
	quarter 0
	quarter 1
	quarter 2
	quarter 3
	v_add_u32 v2, 131072, v2      // next 512-KiB tile
	s_sub_u32 s6, s6, 1
	s_cmp_lg_u32 s6, 0
	s_cbranch_scc1 .Lproduce
#ifdef DIAGNOSTIC
	s_mov_b64 exec, 1
	s_lshl_b32 s9, s2, 3
	v_mov_b32 v3, s9
	v_mov_b32 v4, s14
	v_mov_b32 v5, s15
	global_store_dwordx2 v3, v[4:5], s[12:13]
#endif
	s_waitcnt vmcnt(0)
	finish PRODUCER, PRODUCER_BYTES

	.macro consumer name, rmw
	entry \name
	s_load_dwordx4 s[4:7], s[0:1], 0 // input, lane sums
	s_load_dword s8, s[0:1], 16      // tiles
	s_lshl_b32 s9, s2, 6
	v_add_u32 v1, s9, v0
	v_lshlrev_b32 v1, 2, v1          // byte offset for the lane sum
	v_mov_b32 v2, v1
	v_mov_b32 v3, 0
	s_waitcnt lgkmcnt(0)
	s_lshl_b32 s8, s8, 2             // four grid-stride reads per tile
.Lconsume\@:
	global_load_dword v4, v2, s[4:5]
	.if !\rmw
	v_add_u32 v2, 131072, v2
	.endif
	s_sub_u32 s8, s8, 1
	s_cmp_lg_u32 s8, 0
	s_waitcnt vmcnt(0)
	v_add_u32 v3, v3, v4
	.if \rmw
	v_add_u32 v5, 1, v4
	global_store_dword v2, v5, s[4:5]
	v_add_u32 v2, 131072, v2
	.endif
	s_cbranch_scc1 .Lconsume\@
	global_store_dword v1, v3, s[6:7]
	s_waitcnt vmcnt(0)
	finish \name, 24
	.endm

	consumer xcd_line_consumer, 0
	consumer xcd_line_consumer_rmw, 1

	.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: PRODUCER
    .symbol: PRODUCER_KD
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: tiles, .offset: 8, .size: 4, .value_kind: by_value }
      - { .name: writer_mask, .offset: 12, .size: 4, .value_kind: by_value }
#ifdef DIAGNOSTIC
      - { .name: placement, .offset: 16, .size: 8, .value_kind: global_buffer, .address_space: global }
#endif
    .kernarg_segment_size: PRODUCER_BYTES
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .vgpr_count: 8
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
  - .name: xcd_line_consumer
    .symbol: xcd_line_consumer.kd
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: lane_sums, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: tiles, .offset: 16, .size: 4, .value_kind: by_value }
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .vgpr_count: 8
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
  - .name: xcd_line_consumer_rmw
    .symbol: xcd_line_consumer_rmw.kd
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: lane_sums, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: tiles, .offset: 16, .size: 4, .value_kind: by_value }
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .vgpr_count: 8
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
