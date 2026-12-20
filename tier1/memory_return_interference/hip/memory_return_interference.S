#include "../../../common_hip/gfx942_diagnostic.inc"

// s[8:9] input, s[10:11] output, s12 probe loads, s13 probe lane,
// s14 prime disjoint chain, s15 two single-wave groups. s3 = global wave.
.macro setup
    s_load_dwordx8 s[8:15], s[0:1], 0
    v_readfirstlane_b32 s3, v0
    s_lshr_b32 s3, s3, 6
    s_add_u32 s3, s3, s2
    s_mov_b64 exec, 1
    s_waitcnt lgkmcnt(0)
    s_lshl_b64 s[16:17], 1, s13
    s_lshl_b32 s5, s14, 11
    s_mov_b32 s7, 0
.endm

// Follow 16 links from byte offset s5. Every load uses its predecessor's
// result. Only the sentinel at the end is added to the checksum.
.macro chase path
    s_mov_b32 s4, 16
    .ifc \path,vector
        v_mov_b32 v1, s5
    .endif
.Llink\@:
    .ifc \path,scalar
        s_load_dword s5, s[8:9], s5
        s_waitcnt lgkmcnt(0)
    .else
        global_load_dword v1, v1, s[8:9]
        s_waitcnt vmcnt(0)
    .endif
    s_sub_u32 s4, s4, 1
    s_cmp_lg_u32 s4, 0
    s_cbranch_scc1 .Llink\@
    .ifc \path,vector
        v_readfirstlane_b32 s5, v1
    .endif
    s_add_u32 s7, s7, s5
.endm

.macro finish
    s_mov_b64 exec, 1
    s_lshl_b32 s2, s3, 2
    v_mov_b32 v0, s2
    v_mov_b32 v1, s7
    global_store_dword v0, v1, s[10:11]
    s_waitcnt vmcnt(0)
    s_endpgm
.endm

// Both phases reuse the loops below. The barrier separates conditioning
// from measurement in a single workgroup. In group mode each group has
// one wave and no synchronization with the other group.
.macro serial name, path, observe=0
    diag_begin \name
    setup
    s_mov_b32 s18, 0
    s_cmp_eq_u32 s3, 0
    s_cbranch_scc1 .Lchase_\name
    s_cmp_eq_u32 s15, 0
    s_cbranch_scc1 .Lwarm_\name
    // Match the conditioning work of group 0 with a third, private chain.
    s_mov_b32 s5, 4096
.Lchase_\name:
    chase \path
    s_cmp_lg_u32 s18, 0
    s_cbranch_scc1 .Ldone_\name
    s_cmp_eq_u32 s3, 0
    s_cbranch_scc1 .Lready_\name

.Lwarm_\name:
    s_add_u32 s5, s3, 48
    s_lshl_b32 s5, s5, 7
    .ifc \path,vector
        s_mov_b64 exec, s[16:17]
        v_mov_b32 v1, s5
    .endif
    s_mov_b32 s4, 1
.Lprobe_\name:
    .ifc \path,scalar
        s_load_dword s6, s[8:9], s5
        s_waitcnt lgkmcnt(0)
    .else
        global_load_dword v2, v1, s[8:9]
        s_waitcnt vmcnt(0)
        v_readfirstlane_b32 s6, v2
    .endif
    s_add_u32 s7, s7, s6
    s_sub_u32 s4, s4, 1
    s_cmp_lg_u32 s4, 0
    s_cbranch_scc1 .Lprobe_\name
    s_cmp_lg_u32 s18, 0
    s_cbranch_scc1 .Ldone_\name

.Lready_\name:
    s_mov_b32 s18, 1
    s_mov_b32 s4, s12
    s_cmp_eq_u32 s3, 0
    s_cselect_b32 s5, 0, s5
    // Reconverge for the shared barrier, then restore each wave's active lane.
    s_mov_b64 s[20:21], exec
    s_mov_b64 exec, -1
    s_barrier
    s_mov_b64 exec, s[20:21]
    .if \observe
        s_getreg_b32 s24, hwreg(HW_REG_HW_ID)
        s_getreg_b32 s25, hwreg(HW_REG_XCC_ID)
        s_memrealtime s[20:21]
        s_waitcnt lgkmcnt(0)
    .endif
    s_cmp_eq_u32 s3, 0
    s_cbranch_scc1 .Lchase_\name
    s_cmp_lg_u32 s4, 0
    s_cbranch_scc1 .Lprobe_\name
.Ldone_\name:
    .if \observe
        s_memrealtime s[22:23]
        s_getreg_b32 s26, hwreg(HW_REG_HW_ID)
        s_getreg_b32 s27, hwreg(HW_REG_XCC_ID)
        s_waitcnt lgkmcnt(0)
        // Two slots after the reserved 16 dword checksum area.
        s_lshl_b32 s2, s3, 5
        v_mov_b32 v0, s2
        v_mov_b32 v4, s20
        v_mov_b32 v5, s21
        v_mov_b32 v6, s22
        v_mov_b32 v7, s23
        global_store_dwordx4 v0, v[4:7], s[10:11] offset:64
        // MI300 ISA table 11 requires two states before a VALU overwrite
        // of the data registers of a four-dword global store.
        s_nop 1
        v_mov_b32 v4, s24
        v_mov_b32 v5, s25
        v_mov_b32 v6, s26
        v_mov_b32 v7, s27
        global_store_dwordx4 v0, v[4:7], s[10:11] offset:80
    .endif
    finish
    diag_end \name, 32, 28, 8
.endm

serial return_scalar, scalar
serial return_vector, vector
serial observe_scalar, scalar, 1
serial observe_vector, vector, 1

// One older access on lane 0, then 0..14 younger reads of distinct dwords
// on the selected lane. The same addresses are used for both lane choices.
// The whole wave drains once. Unused destinations contribute zero.
diag_begin return_burst
    setup
    chase vector
    s_mov_b64 exec, s[16:17]
    v_mov_b32 v1, 6144
    global_load_dword v3, v1, s[8:9]
    .irp reg,4,5,6,7,8,9,10,11,12,13,14,15,16,17
        v_mov_b32 v\reg, 0
    .endr
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, 1
    v_mov_b32 v0, 0
    global_load_dword v2, v0, s[8:9]
    s_mov_b64 exec, s[16:17]
    .irp reg,4,5,6,7,8,9,10,11,12,13,14,15,16,17
        s_cmp_eq_u32 s12, (\reg-4)
        s_cbranch_scc1 .Ldrain
        global_load_dword v\reg, v1, s[8:9] offset:((\reg-4)*4)
    .endr
.Ldrain:
    s_waitcnt vmcnt(0)
    .irp reg,4,5,6,7,8,9,10,11,12,13,14,15,16,17
        v_add_u32 v3, v3, v\reg
    .endr
    // Leave one state between the final VALU write and lane extraction.
    // An immediate read on gfx942 can omit v17 at the 14-load endpoint.
    s_nop 0
    v_readfirstlane_b32 s6, v3
    s_add_u32 s7, s7, s6
    s_mov_b64 exec, 1
    v_readfirstlane_b32 s6, v2
    s_add_u32 s7, s7, s6
    finish
diag_end return_burst, 32, 18, 20

#define RETURN_META(K,S,V,WG) DIAG_META(K, 32, S, V, WG, DIAG_PTR(0), DIAG_PTR(8), DIAG_INT(16), DIAG_INT(20), DIAG_INT(24), DIAG_INT(28))
.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - RETURN_META(return_scalar,28,8,1024)
  - RETURN_META(return_vector,28,8,1024)
  - RETURN_META(observe_scalar,28,8,64)
  - RETURN_META(observe_vector,28,8,64)
  - RETURN_META(return_burst,18,20,64)
...
.end_amdgpu_metadata
.section ".note.GNU-stack","",@progbits
