// One round issues WIDTH dwords per lane, followed by one wait.
.amdhsa_code_object_version 6
.text
.protected SYMBOL
.globl SYMBOL
.p2align 8
.type SYMBOL,@function
SYMBOL:
    s_load_dwordx4 s[4:7], s[0:1], 0
    s_load_dwordx2 s[8:9], s[0:1], 16
    v_and_b32 v1, 63, v0
    s_waitcnt lgkmcnt(0)
#ifdef STORE
    v_lshlrev_b32 v3, 16, v1
#endif
    v_mul_lo_u32 v1, s8, v1
#ifdef STORE
    // Every wave stores the same immutable data for a given lane/component.
    // A word missed by any width or opcode remains the host sentinel.
    .set component, 0
    .rept WIDTH
        v_add_u32 v[4+component], component, v3
        .set component, component+1
    .endr
#else
    v_mov_b32 v2, 0
#endif
    .p2alignl 6, 0xbf800000
.Lround:
#ifdef STORE
#if WIDTH == 1
    global_store_dword v1, v4, s[4:5]
#elif WIDTH == 2
    global_store_dwordx2 v1, v[4:5], s[4:5]
#elif WIDTH == 3
    global_store_dwordx3 v1, v[4:6], s[4:5]
#else
    global_store_dwordx4 v1, v[4:7], s[4:5]
#if WIDTH == 8
    global_store_dwordx4 v1, v[8:11], s[4:5] offset:16
#endif
#endif
#else
#if WIDTH == 1
    global_load_dword v4, v1, s[4:5]
#elif WIDTH == 2
    global_load_dwordx2 v[4:5], v1, s[4:5]
#elif WIDTH == 3
    global_load_dwordx3 v[4:6], v1, s[4:5]
#else
    global_load_dwordx4 v[4:7], v1, s[4:5]
#if WIDTH == 8
    global_load_dwordx4 v[8:11], v1, s[4:5] offset:16
#endif
#endif
#endif
    s_sub_u32 s9, s9, 1
    s_cmp_lg_u32 s9, 0
    s_waitcnt vmcnt(0)
#ifndef STORE
    v_add_u32 v2, v2, v4
#endif
    s_cbranch_scc1 .Lround
#ifndef STORE
    .set component, 1
    .rept WIDTH-1
        v_add_u32 v2, v2, v[4+component]
        .set component, component+1
    .endr
    v_lshlrev_b32 v0, 2, v0
    global_store_dword v0, v2, s[6:7]
#endif
    s_endpgm
#define VGPRS 12
#define SGPRS 10
#include "../../../common_hip/vector_bandwidth/kernel_metadata.inc"
