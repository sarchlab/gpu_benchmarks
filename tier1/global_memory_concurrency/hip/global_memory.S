// Built once per operation. A wave traverses aligned groups of 64 dwords.
// All supported payloads and strides are whole waves, so tail tests are scalar.
	.amdhsa_code_object_version 6
	.text
	.protected KERNEL
	.globl KERNEL
	.p2align 8
	.type KERNEL,@function
KERNEL:
	// s[0:1] kernargs, s2 group ID, v0 local work-item ID.
	s_load_dwordx4 s[4:7], s[0:1], 0   // data and verification pointers
	s_load_dwordx2 s[8:9], s[0:1], 16 // payload words and initial index limit
	s_load_dword s10, s[0:1], 24     // distance between consecutive wave accesses
	#ifdef SEEDED_FILL
	s_load_dword s15, s[0:1], 28    // XOR seed for the H2D preconditioning fill
#endif
	v_readfirstlane_b32 s11, v0
	s_lshl_b32 s12, s2, 8
	s_add_u32 s12, s12, s11         // word index of the first lane
	v_and_b32 v1, 63, v0
	v_mov_b32 v5, 0                 // any bad read seen by this lane
#ifdef READ_PATH
	// A partial final bundle can reuse the checked values of its predecessor.
	.irp r,8,9,10,11,12,16,17,18,19,20
	v_mov_b32 v\r, 0
	.endr
#endif
	s_waitcnt lgkmcnt(0)
	s_cmp_ge_u32 s12, s9
	s_cbranch_scc1 .Ldone

	.macro access dst, expected
	v_add_u32 v2, s12, v1
	v_lshlrev_b32 v3, 2, v2
	v_xor_b32 v\expected, 0x5a5a5a5a, v2
#ifdef READ_PATH
#ifdef CONTROL
	v_mov_b32 v\dst, v\expected
#else
	global_load_dword v\dst, v3, s[4:5]
#endif
#elif !defined(CONTROL)
#ifdef SEEDED_FILL
	v_xor_b32 v\expected, s15, v\expected
#endif
	global_store_dword v3, v\expected, s[4:5]
#endif
	s_add_u32 s12, s12, s10
	s_cmp_ge_u32 s12, s8
	.endm

	.macro check dst, expected
	v_xor_b32 v6, v\dst, v\expected
	v_or_b32 v5, v5, v6
	.endm

.Lbundle:
	// Issue up to five independent accesses before consuming any read result.
	access 8, 16
	s_cbranch_scc1 .Ldrain
	access 9, 17
	s_cbranch_scc1 .Ldrain
	access 10, 18
	s_cbranch_scc1 .Ldrain
	access 11, 19
	s_cbranch_scc1 .Ldrain
	access 12, 20
.Ldrain:
#ifdef READ_PATH
	s_waitcnt vmcnt(0)
	check 8, 16
	check 9, 17
	check 10, 18
	check 11, 19
	check 12, 20
#endif
	s_cmp_lt_u32 s12, s8
	s_cbranch_scc1 .Lbundle

.Ldone:
	// One checked completion word per wave. Each group owns a whole status line.
	v_cmp_ne_u32 vcc, 0, v5
	s_or_b64 s[16:17], vcc, vcc
	s_cselect_b32 s14, 1, 0
	s_lshl_b32 s13, s2, 7
	s_lshr_b32 s11, s11, 6
	s_lshl_b32 s11, s11, 2
	s_add_u32 s13, s13, s11
	s_mov_b64 exec, 1
	v_mov_b32 v2, s13
	v_mov_b32 v3, s14
	global_store_dword v2, v3, s[6:7]
	s_waitcnt vmcnt(0)
	s_endpgm
	.size KERNEL, .-KERNEL
	.p2alignl 6, 0xbf800000
	.fill 256, 4, 0xbf800000

	.section .rodata,"a",@progbits
	.p2align 6
	.amdhsa_kernel KERNEL
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 32
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 21
		.amdhsa_accum_offset 24
		.amdhsa_next_free_sgpr 18
	.end_amdhsa_kernel
	.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: KERNEL
    .symbol: KERNEL.kd
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: status, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: words, .offset: 16, .size: 4, .value_kind: by_value }
      - { .name: first_limit, .offset: 20, .size: 4, .value_kind: by_value }
      - { .name: step_words, .offset: 24, .size: 4, .value_kind: by_value }
#ifdef SEEDED_FILL
      - { .name: seed, .offset: 28, .size: 4, .value_kind: by_value }
#endif
    .kernarg_segment_size: 32
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 18
    .vgpr_count: 21
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 256
    .uniform_work_group_size: 1
...
	.end_amdgpu_metadata
	.section ".note.GNU-stack","",@progbits
