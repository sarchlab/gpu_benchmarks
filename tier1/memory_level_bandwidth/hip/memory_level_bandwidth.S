// Built once per operation, burst and cache policy. Each wave streams dwordx4
// accesses over a private contiguous range of 1 KiB slabs; one instruction
// covers one slab. The address advances by one slab per instruction and wraps
// at the range end. BURST instructions form a tile followed by s_waitcnt
// vmcnt(0). With DEVICE_SCOPE the payload accesses carry sc1 (device scope):
// loads then miss the CU's vector L1, and stores write through L2.
// store_ack_latency uses one group, so the group-ID contribution to
// the global wave index is zero even when the group has more than four waves.
#ifndef MAX_GROUP_THREADS
#define MAX_GROUP_THREADS 256
#endif
#ifdef GPUBENCH_GFX950
#define LDS_BYTES 163840
#else
#define LDS_BYTES 65536
#endif
#ifdef DEVICE_SCOPE
#define POLICY sc1
#else
#define POLICY
#endif
.amdhsa_code_object_version 6
.text
.protected KERNEL
.globl KERNEL
.p2align 8
.type KERNEL,@function
KERNEL:
    // s[0:1] kernargs, s2 workgroup ID, v0 local work-item ID.
    s_load_dwordx4 s[4:7], s[0:1], 0       // data, checksum
    s_load_dwordx4 s[8:11], s[0:1], 16      // q (slabs per wave), r (waves with q+1), sweeps, pad
    v_readfirstlane_b32 s12, v0
    s_lshr_b32 s12, s12, 6                 // wave within workgroup
    s_lshl_b32 s13, s2, 2
    s_add_u32 s12, s12, s13                // global wave index g
    v_and_b32 v0, 63, v0                   // lane
    v_lshlrev_b32 v1, 4, v0                // lane byte offset within the slab
#ifdef STORE
    v_lshlrev_b32 v4, 2, v0
    v_xor_b32 v4, 0x5a5a0000, v4
    v_or_b32 v5, 1, v4
    v_or_b32 v6, 2, v4
    v_or_b32 v7, 3, v4
#else
    .set reg, 4
    .rept 4*BURST
        v_mov_b32 v[reg], 0
        .set reg, reg+1
    .endr
#endif
    s_waitcnt lgkmcnt(0)
    // count = q + (g < r); start = g*q + min(g, r)
    s_cmp_lt_u32 s12, s9
    s_cselect_b32 s14, 1, 0
    s_add_u32 s14, s14, s8                 // count (slabs)
    s_min_u32 s15, s12, s9
    s_mul_i32 s16, s12, s8
    s_add_u32 s15, s15, s16                // start slab
    s_lshl_b32 s15, s15, 10
    s_add_u32 s24, s4, s15
    s_addc_u32 s25, s5, 0                  // range start address
    s_lshl_b32 s16, s14, 10
    s_add_u32 s22, s24, s16
    s_addc_u32 s23, s25, 0                 // range end address
    s_mov_b64 s[20:21], s[24:25]           // current slab address
    s_mul_i32 s17, s14, s10                // instructions = sweeps * count
    s_lshr_b32 s18, s17, LOG2_BURST        // full tiles
    s_and_b32 s19, s17, BURST-1            // tail instructions
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Ltail

    .macro access slot
#ifdef STORE
        global_store_dwordx4 v1, v[4:7], s[20:21] POLICY
#else
        global_load_dwordx4 v[4+4*\slot:7+4*\slot], v1, s[20:21] POLICY
#endif
        s_add_u32 s20, s20, 0x400
        s_addc_u32 s21, s21, 0
        s_cmp_eq_u64 s[20:21], s[22:23]
        s_cselect_b64 s[20:21], s[24:25], s[20:21]
    .endm

    .p2alignl 6, 0xbf800000
.Ltile:
    .set slot, 0
    .rept BURST
        access slot
        .set slot, slot+1
    .endr
    s_waitcnt vmcnt(0)
    s_sub_u32 s18, s18, 1
    s_cmp_lg_u32 s18, 0
    s_cbranch_scc1 .Ltile

.Ltail:
    // Up to BURST-1 instructions reuse the tile's slot registers.
    .set slot, 0
    .rept BURST-1
        s_cmp_le_u32 s19, slot
        s_cbranch_scc1 .Ldrain
        access slot
        .set slot, slot+1
    .endr
.Ldrain:
    s_waitcnt vmcnt(0)
#ifndef STORE
    // Checksum of the last value loaded into each slot (zero if never loaded).
    v_mov_b32 v2, 0
    .set reg, 4
    .rept 4*BURST
        v_add_u32 v2, v2, v[reg]
        .set reg, reg+1
    .endr
    s_lshl_b32 s12, s12, 8                 // g * 64 lanes * 4 B
    v_lshlrev_b32 v0, 2, v0
    v_add_u32 v0, s12, v0
    global_store_dword v0, v2, s[6:7]
    s_waitcnt vmcnt(0)
#endif
    s_endpgm
    .size KERNEL, .-KERNEL

    // Instruction-prefetch padding, as emitted by the gfx942 compiler.
    .p2alignl 6, 0xbf800000
    .fill 256, 4, 0xbf800000

    .section .rodata,"a",@progbits
    .p2align 6
    .amdhsa_kernel KERNEL
        // Reserving all LDS limits each CU to one workgroup.
        .amdhsa_group_segment_fixed_size LDS_BYTES
        .amdhsa_private_segment_fixed_size 0
        .amdhsa_kernarg_size 32
        .amdhsa_user_sgpr_kernarg_segment_ptr 1
        .amdhsa_system_sgpr_workgroup_id_x 1
        .amdhsa_system_vgpr_workitem_id 0
        .amdhsa_next_free_vgpr VGPRS
        .amdhsa_accum_offset VGPRS
        .amdhsa_next_free_sgpr 32
    .end_amdhsa_kernel

    .amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: KERNEL
    .symbol: KERNEL.kd
    .args:
      - { .name: data, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: checksum, .offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global }
      - { .name: slabs_per_wave, .offset: 16, .size: 4, .value_kind: by_value }
      - { .name: waves_with_extra_slab, .offset: 20, .size: 4, .value_kind: by_value }
      - { .name: sweeps, .offset: 24, .size: 4, .value_kind: by_value }
      - { .name: unused, .offset: 28, .size: 4, .value_kind: by_value }
    .kernarg_segment_size: 32
    .kernarg_segment_align: 8
    .group_segment_fixed_size: LDS_BYTES
    .private_segment_fixed_size: 0
    .sgpr_count: 32
    .vgpr_count: VGPRS
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: MAX_GROUP_THREADS
    .uniform_work_group_size: 1
...
    .end_amdgpu_metadata
    .section ".note.GNU-stack","",@progbits
