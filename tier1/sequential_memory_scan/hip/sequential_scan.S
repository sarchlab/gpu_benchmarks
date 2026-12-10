// One active lane. The scalar loop counter counts 128-byte lines, and the scalar
// memory base advances by 128 with carry through bit 32.
#ifdef WRITE_SCAN
#define K sequential_scan_write
#define KSIZE 16
#else
#define K sequential_scan_read
#define KSIZE 24
#endif
	.amdhsa_code_object_version 6
	.text
	.protected K
	.globl K
	.p2align 8
	.type K,@function
K:
	s_load_dwordx4 s[4:7], s[0:1], 0
#ifndef WRITE_SCAN
	s_load_dwordx2 s[8:9], s[0:1], 16
#endif
	v_mov_b32 v0, 0
#ifdef WRITE_SCAN
	v_mov_b32 v2, 2
#else
	v_mov_b32 v2, 0
#endif
	s_waitcnt lgkmcnt(0)
#ifdef WRITE_SCAN
	s_lshr_b64 s[8:9], s[6:7], 7
#else
	s_lshr_b64 s[8:9], s[8:9], 7
#endif
.Lnext:
#ifdef WRITE_SCAN
	global_store_dword v0, v2, s[4:5]
#else
	global_load_dword v1, v0, s[4:5]
	s_waitcnt vmcnt(0)
	v_add_u32 v2, v1, v2
#endif
	s_add_u32 s4, s4, 128
	s_addc_u32 s5, s5, 0
	s_sub_u32 s8, s8, 1
	s_cmp_lg_u32 s8, 0
	s_cbranch_scc1 .Lnext
#ifndef WRITE_SCAN
	global_store_dword v0, v2, s[6:7]
#endif
	s_waitcnt vmcnt(0)
	s_endpgm
	.size K, .-K
	.p2alignl 6, 0xbf800000
	.fill 256, 4, 0xbf800000

	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel K
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size KSIZE
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 3
		.amdhsa_accum_offset 4
		.amdhsa_next_free_sgpr 10
	.end_amdhsa_kernel
	.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: K
#ifdef WRITE_SCAN
    .symbol: sequential_scan_write.kd
#else
    .symbol: sequential_scan_read.kd
#endif
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
#ifdef WRITE_SCAN
      - { .name: bytes, .offset: 8, .size: 8, .value_kind: by_value }
#else
      - { .name: checksum, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: bytes, .offset: 16, .size: 8, .value_kind: by_value }
#endif
    .kernarg_segment_size: KSIZE
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 10
    .vgpr_count: 3
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 1
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
