// Entry macros are instantiated by build_asm.py from each family manifest.
// s[0:1] kernargs, s2 workgroup ID, v0 local thread ID. wave64 throughout.
.amdhsa_code_object_version 6
.macro begin name
    .text
    .p2align 8
    .globl \name
    .protected \name
    .type \name,@function
\name:
.endm

// Private 128 B per workgroup, one result dword per wave. Only lane zero writes.
.macro report value
    v_readfirstlane_b32 s11, v0
    s_lshr_b32 s11, s11, 6
    s_lshl_b32 s11, s11, 2
    s_lshl_b32 s12, s2, 7
    s_add_u32 s11, s11, s12
    s_mov_b64 exec, 1
    v_mov_b32 v1, s11
    global_store_dword v1, \value, s[6:7]
    s_waitcnt vmcnt(0)
.endm

.macro conditional_add
    // Half taken, half fall-through for all measured iteration counts.
    s_and_b32 s16, s8, 1
    s_cmp_eq_u32 s16, 0
    s_cbranch_scc1 .Lskip\@
    v_add_u32 v9, 1, v9
.Lskip\@:
.endm

.macro loop_body name, kind, count, independent
    begin \name
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_load_dword s8, s[0:1], 16
    .irp reg,4,5,6,7
    v_mov_b32 v\reg, v0
    .endr
    v_mov_b32 v9, 0
    s_waitcnt lgkmcnt(0)
    .p2alignl 6, 0xbf800000
.Lround_\name:
    .set j,0
    .rept \count
    .set regnum,4+((j%4)*\independent)
    .ifc \kind,index
    v_add_u32 v[regnum], 4, v[regnum]
    .endif
    .ifc \kind,address
    v_add_u32 v[regnum], 1, v[regnum]
    v_lshlrev_b32 v8, 2, v[regnum]
    v_xor_b32 v[regnum], v8, v0
    .endif
    .set j,j+1
    .endr
    .ifc \kind,address
    conditional_add
    .endif
    .ifc \kind,compare
    conditional_add
    .endif
    s_sub_u32 s8, s8, 1
    s_cmp_lg_u32 s8, 0
    s_cbranch_scc1 .Lround_\name
    v_add_u32 v4, v4, v5
    v_add_u32 v4, v4, v6
    v_add_u32 v4, v4, v7
    v_add_u32 v4, v4, v9
    report v4
    s_endpgm
    .size \name, .-\name
.endm

.macro grid_body name, mode
    begin \name
    .ifnc \mode,empty
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_lshl_b32 s10, s2, 8
    v_add_u32 v4, s10, v0
    v_mov_b32 v9, 0
    s_mov_b32 s8, 16
    s_waitcnt lgkmcnt(0)
    .p2alignl 6, 0xbf800000
.Lround_\name:
    .rept 4
    v_add_u32 v4, 256, v4
    v_lshlrev_b32 v8, 2, v4
    v_xor_b32 v10, 0x5a5a5a5a, v4
    .ifc \mode,control_read
    v_mov_b32 v11, v10
    v_xor_b32 v11, v10, v11
    v_or_b32 v9, v9, v11
    .endif
    .endr
    s_sub_u32 s8, s8, 1
    s_cmp_lg_u32 s8, 0
    s_cbranch_scc1 .Lround_\name
    v_xor_b32 v4, v4, v8
    v_xor_b32 v4, v4, v10
    v_xor_b32 v4, v4, v9
    report v4
    .endif
    s_endpgm
    .size \name, .-\name
.endm

.macro vmem_body name, mode, k, isread, control
    begin \name
    s_load_dwordx4 s[4:7], s[0:1], 0
    s_load_dwordx2 s[8:9], s[0:1], 16 // rounds, instruction stride
    s_load_dword s10, s[0:1], 24      // group stride
    s_lshl_b32 s17, s2, 19           // workgroup's private 512 KiB
    s_mov_b32 s14, 0
    v_mov_b32 v8, 0
    v_mov_b32 v1, 1
    s_waitcnt lgkmcnt(0)
    .set j,1
    .rept \k-1
    v_add_u32 v[8+j], s9, v[7+j]
    .set j,j+1
    .endr
    .p2alignl 6, 0xbf800000
.Lround_\name:
    s_add_u32 s15, s17, s14
    s_add_u32 s12, s4, s15
    s_addc_u32 s13, s5, 0
    .set j,0
    .rept \k
    .if \isread
      .if \control
      v_add_u32 v[8+\k+j], s15, v[8+j]
      .else
      global_load_dword v[8+\k+j], v[8+j], s[12:13]
      .endif
    .else
      .if !\control
      global_store_dword v[8+j], v1, s[12:13]
      .endif
    .endif
    .set j,j+1
    .endr
    s_waitcnt vmcnt(0)
    .if !\isread
    v_add_u32 v1, 1, v1
    .endif
    s_add_u32 s14, s14, s10
    s_and_b32 s14, s14, 0x7ffff
    s_sub_u32 s8, s8, 1
    s_cmp_lg_u32 s8, 0
    s_cbranch_scc1 .Lround_\name
    v_mov_b32 v4, 0
    .if \isread
    // Check all final load destinations against the absolute byte offsets.
    .set j,0
    .rept \k
    v_add_u32 v2, s15, v[8+j]
    v_xor_b32 v2, v2, v[8+\k+j]
    v_or_b32 v4, v4, v2
    .set j,j+1
    .endr
    v_cmp_ne_u32 vcc, 0, v4
    s_or_b64 s[12:13], vcc, vcc
    s_cselect_b32 s11, 1, 0
    v_mov_b32 v4, s11
    .endif
    report v4
    s_endpgm
    .size \name, .-\name
.endm
