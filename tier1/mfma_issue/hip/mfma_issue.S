#include "../../../common_hip/gfx942_diagnostic.inc"

// Both operands hold packed ones. Accumulate K into every FP32 element
// on each issue. Interleave four independent 4-VGPR tiles or reuse one.
.macro matrix name, opcode, ones, chains
    diag_begin \name
    s_load_dwordx4 s[4:7], s[0:1], 0
    v_mov_b32 v2, \ones
    v_mov_b32 v3, \ones
    v_mov_b32 v4, \ones
    v_mov_b32 v5, \ones
    .set i, 0
    .rept 16
        v_mov_b32 v[8+i], 0
        .set i, i+1
    .endr
    s_waitcnt lgkmcnt(0)
    .p2alignl 6, 0xbf800000
.Lissue_\name:
    .set i, 0
    .rept 16
        .set c, 8 + (i % \chains)*4
        \opcode v[c:c+3], v[2:3], v[4:5], v[c:c+3]
        .set i, i+1
    .endr
    s_sub_u32 s6, s6, 16
    s_cmp_lg_u32 s6, 0
    s_cbranch_scc1 .Lissue_\name

    // Keep the drain and result stores outside the repeated body.
    s_nop 7
    .if \chains == 4
        v_lshlrev_b32 v0, 6, v0
    .else
        v_lshlrev_b32 v0, 4, v0
    .endif
    .set i, 0
    .rept \chains
        global_store_dwordx4 v0, v[8+4*i:11+4*i], s[4:5] offset:(16*i)
        .set i, i+1
    .endr
    s_waitcnt vmcnt(0)
    s_endpgm
    diag_end \name, 16, 8, 24
.endm
.irp n, 1,4
    matrix mfma_fp16_c\n, v_mfma_f32_16x16x16_f16, 0x3c003c00, \n
    matrix mfma_bf16_c\n, v_mfma_f32_16x16x16_bf16, 0x3f803f80, \n
    matrix mfma_fp8_c\n, v_mfma_f32_16x16x32_fp8_fp8, 0x40404040, \n
.endr
#define META(K) DIAG_META(K, 16, 8, 24, 1024, DIAG_PTR(0), DIAG_INT(8), DIAG_INT(12))
.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - META(mfma_fp16_c1)
  - META(mfma_fp16_c4)
  - META(mfma_bf16_c1)
  - META(mfma_bf16_c4)
  - META(mfma_fp8_c1)
  - META(mfma_fp8_c4)
...
.end_amdgpu_metadata
.section ".note.GNU-stack","",@progbits
