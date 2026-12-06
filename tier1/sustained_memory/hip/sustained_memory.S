// 32 independent packed dwordx4 accesses in a tile. BURST controls only
// wait placement, leaving the address sequence and branch count identical.
.amdhsa_code_object_version 6
.text
.protected SYMBOL
.globl SYMBOL
.p2align 8
.type SYMBOL,@function
SYMBOL:
    s_load_dwordx4 s[4:7], s[0:1], 0       // data and checksum pointers
    s_load_dwordx2 s[8:9], s[0:1], 16       // power-of-two wave span, total ops
    v_readfirstlane_b32 s10, v0            // first work-item of this wave
#ifdef STORE
    v_lshlrev_b32 v4, 8, v0
    v_add_u32 v5, 1, v4
    v_add_u32 v6, 2, v4
    v_add_u32 v7, 3, v4
#endif
    v_and_b32 v0, 63, v0
    v_lshlrev_b32 v0, 4, v0                // vector byte offset within 1 KiB slab
    s_waitcnt lgkmcnt(0)
    s_lshr_b32 s14, s10, 6
    s_mul_i32 s13, s14, s8
    s_sub_u32 s11, s8, 1
    s_lshr_b32 s9, s9, 5                   // number of 32-instruction tiles
    .set slot, 0
    .rept 32
        s_and_b32 s12, s11, slot*1024       // wrap within this wave's ring
        s_add_u32 s12, s12, s13
        s_add_u32 s[16+2*slot], s4, s12
        s_addc_u32 s[17+2*slot], s5, 0
        .set slot, slot+1
    .endr

    .p2alignl 6, 0xbf800000
.Ltile:
    .set slot, 0
    .rept 32
#ifdef STORE
        global_store_dwordx4 v0, v[4:7], s[16+slot*2:17+slot*2]
#else
        // Tuple starts must be even on gfx942. Keep v0 for addressing;
        // v4:v5 overlap only between the farthest pair and are never consumed.
        .if slot == 0
            .set dest, 2
        .elseif slot == 31
            .set dest, 4
        .else
            .set dest, 4+4*slot
        .endif
        global_load_dwordx4 v[dest:dest+3], v0, s[16+slot*2:17+slot*2]
#endif
#if BURST != 0
        .if ((slot + 1) % BURST) == 0
            s_waitcnt vmcnt(0)
        .endif
#endif
        .set slot, slot+1
    .endr
    s_sub_u32 s9, s9, 1
    s_cmp_lg_u32 s9, 0
    s_cbranch_scc1 .Ltile
#if BURST == 0
    s_waitcnt vmcnt(0)
#endif
#ifndef STORE
    v_mov_b32 v1, v2
    .set word, 3
    .rept 125
        .if (word != 4) && (word != 5)
            v_add_u32 v1, v1, v[word]
        .endif
        .set word, word+1
    .endr
    s_lshl_b32 s10, s10, 2
    v_lshrrev_b32 v0, 2, v0
    v_add_u32 v0, s10, v0
    global_store_dword v0, v1, s[6:7]
#endif
    s_endpgm
#ifdef STORE
#define VGPRS 8
#else
#define VGPRS 128
#endif
#define SGPRS 80
#include "../../../common_hip/vector_bandwidth/kernel_metadata.inc"
