// One full-wave producer, gap independent VALU instructions, consumer and
// checksum per iteration. Inputs are invariant; v2 is the only recurrence
// outside the loop counter. v0 is the work-item ID in the one workgroup.
#include "sequence.h"
.amdhsa_code_object_version 6

.macro fill pair, gap
    // No filler consumes a previous filler result. Rotate the destinations
    // v16..31 so short ALU writes are not immediately overwritten.
    .set index, 0
    .rept \gap
        .ifc \pair,valu_valu
            v_lshlrev_b32 v[16+(index%16)], 1, v4
        .else
            v_add_u32 v[16+(index%16)], v4, v5
        .endif
        .set index, index+1
    .endr
.endm

.macro body_valu_valu mode, gap, name
    v_add_u32 v10, 1, v4
    fill valu_valu, \gap
    .ifc \mode,dependent
        v_xor_b32 v3, 4, v10
    .else
        v_xor_b32 v3, 4, v5
    .endif
.endm
.macro body_valu_salu mode, gap, name
    v_cmp_lt_i32_e32 vcc, -1, v0
    fill valu_salu, \gap
    .ifc \mode,dependent
        s_and_b64 s[12:13], 1, vcc
    .else
        s_and_b64 s[12:13], 1, s[10:11]
    .endif
    v_mov_b32 v3, s12
.endm

// The branch source is implicit. Write the condition itself or a scratch
// pair, leaving the preinitialized all-ones mask live in the latter case.
// An unexpectedly taken branch skips the checksum update and fails validation.
.macro body_valu_branch mode, gap, name
    .ifc \mode,dependent
        v_cmp_lt_i32_e64 vcc, -1, v0
    .else
        v_cmp_lt_i32_e64 s[8:9], -1, v0
    .endif
    fill valu_branch, \gap
    s_cbranch_vccz .Ltail_\name
.endm
.macro body_salu_branch mode, gap, name
    .ifc \mode,dependent
        s_mov_b64 exec, -1
    .else
        s_mov_b64 s[8:9], -1
    .endif
    fill salu_branch, \gap
    s_cbranch_execz .Ltail_\name
.endm
.macro body_salu_valu mode, gap, name
    s_add_u32 s8, s6, 1
    fill salu_valu, \gap
    .ifc \mode,dependent
        v_xor_b32 v3, s8, v4
    .else
        v_xor_b32 v3, s7, v4
    .endif
.endm

// Read the low dword of this thread's sentinel. No other lane can write it.
.macro body_valu_vmem mode, gap, name
    v_lshlrev_b32 v10, 3, v0
    fill valu_vmem, \gap
    .ifc \mode,dependent
        global_load_dword v3, v10, s[4:5]
    .else
        global_load_dword v3, v6, s[4:5]
    .endif
    s_waitcnt vmcnt(0)
.endm
.macro body_valu_lds mode, gap, name
    v_lshlrev_b32 v10, 2, v0
    fill valu_lds, \gap
    .ifc \mode,dependent
        ds_read_b32 v3, v10
    .else
        ds_read_b32 v3, v6
    .endif
    s_waitcnt lgkmcnt(0)
.endm
.macro body_firstlane mode, gap, name
    v_readfirstlane_b32 s8, v5
    fill firstlane, \gap
    .ifc \mode,dependent
        s_add_u32 s12, s8, 1
    .else
        s_add_u32 s12, s7, 1
    .endif
    v_mov_b32 v3, s12
.endm

.macro sequence name, pair, mode, gap, lds
    lk_kernel_begin \name
    .ifc \pair,salu_branch
        s_mov_b64 exec, -1
    .endif
    s_mov_b64 vcc, -1
    s_mov_b64 s[10:11], -1
    s_mov_b32 s6, 2
    s_mov_b32 s7, 3
    v_mov_b32 v2, 0
    v_mov_b32 v3, 1
    v_mov_b32 v4, 2
    v_mov_b32 v5, 3
    .ifc \pair,valu_vmem
        s_load_dwordx2 s[4:5], s[0:1], 0
        v_lshlrev_b32 v6, 3, v0
    .endif
    .ifc \pair,valu_lds
        v_lshlrev_b32 v6, 2, v0
        v_mov_b32 v7, 7
        ds_write_b32 v6, v7
    .endif
    s_waitcnt lgkmcnt(0)
    .p2alignl 6, 0xbf800000
.Lloop_\name:
    body_\pair \mode, \gap, \name
    v_add_u32 v2, v2, v3
.Ltail_\name:
    s_add_i32 s3, s3, -1
    s_cmp_lg_u32 s3, 0
    s_cbranch_scc1 .Lloop_\name
    v_mov_b32 v3, 0
    lk_kernel_end \name, 2, 14, \lds
.endm

.macro emit pair, gap, mode
    .ifc \pair,valu_lds
        sequence seq_\pair\()_\mode\()_g\gap, \pair, \mode, \gap, SEQ_LDS_BYTES
    .else
        sequence seq_\pair\()_\mode\()_g\gap, \pair, \mode, \gap, 0
    .endif
.endm
#define PAIR(P,I,L) , P
#define GAP(P,L,G) , G
.irp pair SEQ_PAIRS(PAIR)
.irp gap SEQ_GAPS(GAP, , )
    emit \pair, \gap, dependent
    emit \pair, \gap, independent
.endr
.endr
lk_text_end
#define META(P,L,G) LK_METADATA_LDS(seq_##P##_dependent_g##G,14,L), \
                    LK_METADATA_LDS(seq_##P##_independent_g##G,14,L),
#define META_PAIR(P,I,L) SEQ_GAPS(META,P,L)
.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels: [ SEQ_PAIRS(META_PAIR) ]
...
.end_amdgpu_metadata
.section ".note.GNU-stack","",@progbits
