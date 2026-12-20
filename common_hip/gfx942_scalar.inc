#include "gfx942_diagnostic.inc"

// One address per wave. Groups of 16 waves visit successive sectors.
// id/16 < 72 and 1 <= sectors <= 64, hence multiplying by ceil(65536 /
// sectors) and shifting right by 16 gives the exact integer quotient.
.macro service name, op, init
    diag_begin \name
    s_load_dwordx8 s[8:15], s[0:1], 0
    s_load_dwordx2 s[16:17], s[0:1], 32
    s_lshr_b32 s3, s2, 4
    s_and_b32 s4, s2, 15
    s_waitcnt lgkmcnt(0)
    s_mul_i32 s5, s3, s17
    s_lshr_b32 s5, s5, 16
    s_mul_i32 s5, s5, s13
    s_sub_u32 s3, s3, s5
    s_mul_i32 s3, s3, s15
    s_add_u32 s3, s3, s14
    s_lshl_b32 s3, s3, 4
    s_mul_i32 s4, s4, s16
    s_add_u32 s3, s3, s4        // dword index
    s_lshl_b32 s4, s3, 2
    s_add_u32 s8, s8, s4
    s_addc_u32 s9, s9, 0
    s_mov_b32 s5, 0
    s_mov_b32 s6, 0x100000
    s_mov_b64 exec, 1

    .ifc \init,store
        s_store_dword s6, s[8:9], 0 glc
        s_waitcnt lgkmcnt(0)
    .endif
    .ifc \init,dec
        s_atomic_dec s6, s[8:9], 0 glc
        s_waitcnt lgkmcnt(0)
    .endif
    .ifc \op,add
        v_mov_b32 v0, 0
        v_mov_b32 v1, -1
    .endif

    .p2alignl 6, 0xbf800000
.Lloop_\name:
    .ifc \op,dec
        s_mov_b32 s7, s6
        s_atomic_dec s7, s[8:9], 0 glc
        s_waitcnt lgkmcnt(0)
    .endif
    .ifc \op,load
        s_load_dword s7, s[8:9], 0 glc
        s_waitcnt lgkmcnt(0)
    .endif
    .ifc \op,add
        global_atomic_add v2, v0, v1, s[8:9] sc0
        s_waitcnt vmcnt(0)
        v_readfirstlane_b32 s7, v2
    .endif
    s_add_u32 s5, s5, s7
    s_sub_u32 s12, s12, 1
    s_cmp_lg_u32 s12, 0
    s_cbranch_scc1 .Lloop_\name

    s_lshl_b32 s2, s2, 3
    v_mov_b32 v0, s2
    v_mov_b32 v2, s3
    v_mov_b32 v3, s5
    global_store_dwordx2 v0, v[2:3], s[10:11]
    s_waitcnt vmcnt(0)
    s_endpgm
    diag_end \name, 40, 18, 4
.endm
#define SERVICE_META(K) DIAG_META(K, 40, 18, 4, 64, DIAG_PTR(0), DIAG_PTR(8), DIAG_INT(16), DIAG_INT(20), DIAG_INT(24), DIAG_INT(28), DIAG_INT(32), DIAG_INT(36))
