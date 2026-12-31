// MIT License
//
// Copyright (C) Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Linearized FP32 64x64x64 hipBLASLt setup, ending before any matrix load.
// Preserve the exact encodings. See README.md for provenance and the digest.

// +0x000
    s_nop 0
    s_and_b32 s20, 0x3fffffff, s2
    s_lshr_b32 s21, s2, 30
    s_mov_b32 s22, s3
    s_cmp_eq_u32 s21, 3
    s_cmp_eq_u32 s21, 0
    s_add_u32 s0, s0, 16
    s_addc_u32 s1, s1, 0

// +0x024
    s_load_dword s35, s[0:1], 0x1c
    s_load_dwordx8 s[36:43], s[0:1], 0x20
    s_load_dwordx4 s[44:47], s[0:1], 0x40
    s_load_dwordx2 s[48:49], s[0:1], 0x50
    s_mov_b64 s[28:29], s[6:7]
    s_mov_b64 s[30:31], s[8:9]
    s_mov_b64 s[32:33], s[10:11]
    s_mov_b32 s34, s12
    s_mov_b32 s11, s4
    s_mov_b32 s23, s5
    s_mov_b32 s2, s13
    s_mov_b32 s3, s14
    s_mov_b32 s4, s15
    s_and_b32 s10, s22, 0xffff0000
    s_lshr_b32 s10, s10, 16
    s_and_b32 s50, s22, 0xffff
    s_mov_b32 s5, s21
    s_mov_b32 m0, 0x4a00

// +0x088
    v_mov_b32_e32 v40, v0
    s_lshr_b32 s56, s11, 16
    s_ff1_i32_b32 s56, s56
    s_lshr_b32 s57, s11, 22
    s_cmp_gt_i32 s56, 0
    s_lshr_b32 s53, s23, s56
    s_lshl_b32 s53, s53, s56
    s_cmp_ge_u32 s2, s53
    s_cmp_eq_u32 s57, 0
    v_cvt_f64_u32_e32 v[14:15], s57
    v_rcp_f64_e32 v[14:15], v[14:15]
    v_cvt_f64_u32_e32 v[16:17], s2
    v_mul_f64 v[14:15], v[14:15], v[16:17]
    v_cvt_u32_f64_e32 v14, v[14:15]
    v_mul_lo_u32 v15, v14, s57
    v_sub_u32_e32 v16, s2, v15
    v_cmpx_ge_u32_e64 exec, v16, s57
    v_add_u32_e64 v14, v14, 1
    s_mov_b64 exec, -1
    v_mul_lo_u32 v15, v14, s57
    v_sub_u32_e32 v16, s2, v15
    v_readfirstlane_b32 s53, v14
    v_readfirstlane_b32 s54, v16
    s_mul_i32 s53, s53, s57
    s_lshr_b32 s54, s54, s56
    s_add_u32 s53, s53, s54
    v_cvt_f64_u32_e32 v[14:15], s57
    v_rcp_f64_e32 v[14:15], v[14:15]
    v_cvt_f64_u32_e32 v[16:17], s23
    v_mul_f64 v[14:15], v[14:15], v[16:17]
    v_cvt_u32_f64_e32 v14, v[14:15]
    v_mul_lo_u32 v15, v14, s57
    v_sub_u32_e32 v16, s23, v15
    v_cmpx_ge_u32_e64 exec, v16, s57
    v_add_u32_e64 v14, v14, 1
    s_mov_b64 exec, -1
    v_readfirstlane_b32 s54, v14
    s_mul_i32 s54, s54, s57
    s_sub_u32 s55, s23, s54
    s_cmp_gt_u32 s2, s54
    s_cselect_b32 s54, s55, s57
    s_lshr_b32 s54, s54, s56
    s_bfm_b32 s55, s56, 0
    s_and_b32 s55, s2, s55
    s_mul_i32 s54, s54, s55
    s_add_u32 s2, s53, s54
    s_cmp_eq_u32 s21, 3
    s_cmp_eq_u32 s21, 0

// +0x16c
    v_and_b32_e32 v9, 63, v40
    v_and_b32_e32 v8, 15, v9
    v_lshrrev_b32_e32 v9, 4, v9
    v_lshl_add_u32 v8, v9, 6, v8
    v_and_b32_e32 v10, 63, v40
    v_and_b32_e32 v9, 15, v10
    v_lshlrev_b32_e32 v9, 7, v9
    v_lshrrev_b32_e32 v10, 4, v10
    v_lshl_add_u32 v9, v10, 2, v9
    v_lshrrev_b32_e32 v10, 6, v40
    v_lshrrev_b32_e32 v10, 0, v10
    s_mov_b32 s16, 0x200
    v_mul_lo_u32 v10, s16, v10
    v_add_u32_e32 v6, v10, v8
    v_lshlrev_b32_e32 v6, 2, v6
    v_lshrrev_b32_e32 v11, 8, v6
    v_lshl_add_u32 v6, v11, 6, v6
    v_lshrrev_b32_e32 v8, 6, v40
    v_lshrrev_b32_e32 v8, 0, v8
    s_mov_b32 s16, 32
    v_mul_lo_u32 v8, s16, v8
    v_add_u32_e32 v7, v8, v9
    v_lshlrev_b32_e32 v7, 2, v7
    v_lshrrev_b32_e32 v10, 9, v7
    v_lshl_add_u32 v7, v10, 5, v7
    v_add_co_u32_e32 v7, vcc, 0x2800, v7
    v_lshrrev_b32_e32 v9, 2, v40
    v_and_b32_e32 v8, 3, v40
    v_lshlrev_b32_e32 v8, 2, v8
    v_mov_b32_e32 v12, v9
    v_lshrrev_b32_e32 v10, 5, v40
    v_and_b32_e32 v11, 31, v40
    v_lshlrev_b32_e32 v11, 2, v11
    v_mov_b32_e32 v13, v11
    v_mul_u32_u24_e32 v4, 16, v12
    v_add_u32_e32 v4, v8, v4
    v_lshlrev_b32_e32 v4, 2, v4
    v_lshrrev_b32_e32 v14, 8, v4
    v_lshl_add_u32 v4, v14, 6, v4
    v_mul_u32_u24_e32 v5, 0x80, v10
    v_add_u32_e32 v5, v13, v5
    v_lshlrev_b32_e32 v5, 2, v5
    v_lshrrev_b32_e32 v14, 9, v5
    v_lshl_add_u32 v5, v14, 5, v5
    v_add_co_u32_e32 v5, vcc, 0x2800, v5
    v_mov_b32_e32 v16, 16
    v_mov_b32_e32 v15, s28
    v_cvt_f32_u32_e32 v14, v16
    v_rcp_iflag_f32_e32 v14, v14
    v_cvt_f32_u32_e32 v17, v15
    v_mul_f32_e32 v14, v14, v17
    v_cvt_u32_f32_e32 v14, v14
    v_mul_u32_u24_e32 v17, v14, v16
    v_sub_u32_e32 v17, v15, v17
    v_cmp_ne_u32_e64 vcc, v17, 0
    v_addc_co_u32_e64 v14, vcc, v14, 0, vcc
    v_mov_b32_e32 v16, 16
    v_mov_b32_e32 v15, s29
    v_readfirstlane_b32 s15, v14
    v_cvt_f32_u32_e32 v14, v16
    v_rcp_iflag_f32_e32 v14, v14
    v_cvt_f32_u32_e32 v17, v15
    v_mul_f32_e32 v14, v14, v17
    v_cvt_u32_f32_e32 v14, v14
    v_mul_u32_u24_e32 v17, v14, v16
    v_sub_u32_e32 v17, v15, v17
    v_cmp_ne_u32_e64 vcc, v17, 0
    v_addc_co_u32_e64 v14, vcc, v14, 0, vcc
    s_nop 0
    v_readfirstlane_b32 s24, v14
    s_waitcnt lgkmcnt(0)
    s_mul_i32 s16, s15, s24
    s_and_b32 s17, s50, 0xfff
    s_mul_i32 s16, s16, s17
    v_cvt_f32_u32_e32 v14, s16
    v_rcp_iflag_f32_e32 v14, v14
    v_cvt_f32_u32_e32 v15, s2
    v_mul_f32_e32 v14, v14, v15
    v_cvt_u32_f32_e32 v14, v14
    v_mul_u32_u24_e64 v15, v14, s16
    v_sub_u32_e32 v15, s2, v15
    v_cmpx_eq_u32_e64 exec, v15, s16
    v_add_u32_e32 v14, 1, v14
    s_mov_b64 exec, -1
    v_cmpx_gt_u32_e64 exec, v15, s16
    v_sub_u32_e64 v14, v14, 1
    s_mov_b64 exec, -1
    v_readfirstlane_b32 s16, v14
    s_mov_b32 s4, s16
    s_mul_i32 s16, s24, s15
    s_mul_i32 s16, s16, s4
    s_mul_i32 s16, s16, s17
    s_sub_u32 s2, s2, s16
    v_cvt_f32_u32_e32 v14, s15
    v_rcp_iflag_f32_e32 v14, v14
    v_cvt_f32_u32_e32 v15, s2
    v_mul_f32_e32 v14, v14, v15
    v_cvt_u32_f32_e32 v14, v14
    v_mul_u32_u24_e64 v15, v14, s15
    v_sub_u32_e32 v15, s2, v15
    v_cmpx_eq_u32_e64 exec, v15, s15
    v_add_u32_e32 v14, 1, v14
    s_mov_b64 exec, -1
    v_cmpx_gt_u32_e64 exec, v15, s15
    v_sub_u32_e64 v14, v14, 1
    s_mov_b64 exec, -1
    v_readfirstlane_b32 s16, v14
    s_mov_b32 s3, s16
    s_mul_i32 s16, s3, s15
    s_sub_u32 s2, s2, s16
    s_and_b32 s16, s5, 0xff
    s_cmp_eq_u32 s16, 3
    s_sub_u32 s32, s32, 16
    s_subb_u32 s33, s33, 0
    s_sub_u32 s34, s34, 16
    s_subb_u32 s35, s35, 0
    v_cmp_eq_f32_e64 vcc, s40, 0
    s_and_b32 s16, s50, 0xfff
    s_cmp_eq_u32 s16, 1
    s_mov_b64 s[6:7], 0
    s_mov_b32 s8, 2
    s_mov_b32 s9, 2
    s_mov_b32 s16, s11
    s_sext_i32_i16 s16, s16
    s_cmp_gt_i32 s16, 1
    s_mov_b32 s16, s16
    v_cvt_f64_u32_e32 v[14:15], s16
    v_rcp_f64_e32 v[14:15], v[14:15]
    v_cvt_f64_u32_e32 v[16:17], s3
    v_mul_f64 v[14:15], v[14:15], v[16:17]
    v_cvt_u32_f64_e32 v14, v[14:15]
    v_mul_lo_u32 v15, v14, s16
    v_sub_u32_e32 v16, s3, v15
    v_cmpx_ge_u32_e64 exec, v16, s16
    v_add_u32_e64 v14, v14, 1
    s_mov_b64 exec, -1
    v_readfirstlane_b32 s17, v14
    s_mul_i32 s20, s17, s16
    s_sub_u32 s20, s3, s20
    s_mul_i32 s20, s20, s15
    s_add_u32 s20, s20, s2
    v_cvt_f64_u32_e32 v[14:15], s16
    v_rcp_f64_e32 v[14:15], v[14:15]
    v_cvt_f64_u32_e32 v[16:17], s24
    v_mul_f64 v[14:15], v[14:15], v[16:17]
    v_cvt_u32_f64_e32 v14, v[14:15]
    v_mul_lo_u32 v15, v14, s16
    v_sub_u32_e32 v16, s24, v15
    v_cmpx_ge_u32_e64 exec, v16, s16
    v_add_u32_e64 v14, v14, 1
    s_mov_b64 exec, -1
    v_readfirstlane_b32 s18, v14
    s_mul_i32 s19, s16, s18
    s_sub_u32 s19, s24, s19
    s_cmp_eq_u32 s19, 0
    s_cmov_b32 s19, s16
    s_cmp_ge_u32 s17, s18
    s_cselect_b32 s18, s19, s16
    v_cvt_f64_u32_e32 v[14:15], s18
    v_rcp_f64_e32 v[14:15], v[14:15]
    v_cvt_f64_u32_e32 v[16:17], s20
    v_mul_f64 v[14:15], v[14:15], v[16:17]
    v_cvt_u32_f64_e32 v14, v[14:15]
    v_mul_lo_u32 v15, v14, s18
    v_sub_u32_e32 v16, s20, v15
    v_cmpx_ge_u32_e64 exec, v16, s18
    v_add_u32_e64 v14, v14, 1
    s_mov_b64 exec, -1
    v_mul_lo_u32 v15, v14, s18
    v_sub_u32_e32 v16, s20, v15
    v_readfirstlane_b32 s2, v14
    v_readfirstlane_b32 s3, v16
    s_mul_i32 s3, s2, s18
    s_sub_u32 s3, s20, s3
    s_mul_i32 s17, s17, s16
    s_add_u32 s3, s3, s17
    v_mov_b32_e32 v14, v8
    v_mov_b32_e32 v15, v10
    v_add_co_u32_e32 v16, vcc, 8, v15
    v_mov_b32_e32 v17, v9
    v_add_co_u32_e32 v18, vcc, 64, v17
    v_mov_b32_e32 v19, v11
    s_mul_i32 s16, s2, 16
    s_sub_u32 s16, s28, s16
    s_sub_u32 s16, s16, 4
    v_mov_b32_e32 v20, s16
    v_min_i32_e32 v14, v20, v14

// +0x4fc
    s_mul_hi_u32 s19, s2, 16
    s_mul_i32 s18, s2, 16
    s_and_b32 s16, s50, 0x8000
    s_mul_hi_u32 s17, 0x80, s6
    s_mul_i32 s16, 0x80, s6
    s_mul_hi_u32 s17, s16, s36
    s_mul_i32 s16, s16, s36
    s_add_u32 s18, s18, s16
    s_addc_u32 s19, s19, s17
    s_mov_b64 s[26:27], 1
    s_sub_u32 s16, s28, 1
    s_mul_hi_u32 s17, 1, s16
    s_mul_i32 s16, 1, s16
    s_add_u32 s26, s26, s16
    s_addc_u32 s27, s27, s17
    s_sub_u32 s16, s31, 1
    s_mul_hi_u32 s17, s36, s16
    s_mul_i32 s16, s36, s16
    s_add_u32 s26, s26, s16
    s_addc_u32 s27, s27, s17
    s_sub_u32 s26, s26, s18
    s_subb_u32 s27, s27, s19
    s_lshl_b64 s[26:27], s[26:27], 2
    s_add_u32 s26, s26, 16
    s_addc_u32 s27, s27, 0
    s_cmp_eq_u32 s27, 0
    s_cselect_b32 s54, s26, -1
    s_and_b32 s20, s5, 0xff
    s_cmp_eq_u32 s20, 3
    s_mul_hi_u32 s17, s37, s4
    s_mul_i32 s16, s37, s4
    s_add_u32 s18, s18, s16
    s_addc_u32 s19, s19, s17
    s_lshl_b64 s[18:19], s[18:19], 2
    s_add_u32 s52, s32, s18
    s_addc_u32 s53, s33, s19
    s_mov_b32 s55, 0x20000
    s_mul_hi_u32 s19, s3, 16
    s_mul_i32 s18, s3, 16
    s_mul_hi_u32 s19, s18, s38
    s_mul_i32 s18, s18, s38
    s_and_b32 s16, s50, 0x8000
    s_mul_hi_u32 s17, 0x80, s6
    s_mul_i32 s16, 0x80, s6
    s_add_u32 s18, s18, s16
    s_addc_u32 s19, s19, s17
    s_mov_b64 s[60:61], 1
    s_sub_u32 s16, s31, 1
    s_mul_hi_u32 s17, 1, s16
    s_mul_i32 s16, 1, s16
    s_add_u32 s60, s60, s16
    s_addc_u32 s61, s61, s17
    s_sub_u32 s16, s29, 1
    s_mul_hi_u32 s17, s38, s16
    s_mul_i32 s16, s38, s16
    s_add_u32 s60, s60, s16
    s_addc_u32 s61, s61, s17
    s_sub_u32 s60, s60, s18
    s_subb_u32 s61, s61, s19
    s_lshl_b64 s[60:61], s[60:61], 2
    s_add_u32 s60, s60, 16
    s_addc_u32 s61, s61, 0
    s_cmp_eq_u32 s61, 0
    s_cselect_b32 s58, s60, -1
    s_and_b32 s20, s5, 0xff
    s_cmp_eq_u32 s20, 3
    s_mul_hi_u32 s17, s39, s4
    s_mul_i32 s16, s39, s4
    s_add_u32 s18, s18, s16
    s_addc_u32 s19, s19, s17
    s_lshl_b64 s[18:19], s[18:19], 2
    s_add_u32 s56, s34, s18
    s_addc_u32 s57, s35, s19
    s_mov_b32 s59, 0x20000
    v_mul_lo_u32 v20, s36, v17

// +0x654
    v_add_co_u32_e32 v0, vcc, v14, v20
    v_add_u32_e32 v0, 4, v0
    v_lshlrev_b32_e32 v0, 2, v0
    v_mul_lo_u32 v20, s36, v18
    v_add_co_u32_e32 v1, vcc, v14, v20
    v_add_u32_e32 v1, 4, v1
    v_lshlrev_b32_e32 v1, 2, v1
    v_mul_lo_u32 v20, s38, v15
    v_add_co_u32_e32 v2, vcc, v19, v20
    v_add_u32_e32 v2, 4, v2
    v_lshlrev_b32_e32 v2, 2, v2
    v_mul_lo_u32 v20, s38, v16
    v_add_co_u32_e32 v3, vcc, v19, v20
    v_add_u32_e32 v3, 4, v3
    v_lshlrev_b32_e32 v3, 2, v3
    s_and_b32 s17, s50, 0xfff
    s_mov_b32 s51, 0x200
    s_mul_i32 s17, s17, s51
    s_and_b32 s16, s50, 0x8000
    s_cmov_b32 s17, 0x200
    s_mul_i32 s51, s17, s36
    s_and_b32 s17, s50, 0xfff
    s_mov_b32 s66, 0x200
    s_mul_i32 s17, s17, s66
    s_and_b32 s16, s50, 0x8000
    s_cselect_b32 s66, s66, s17
    s_lshr_b32 s13, s31, 7
    s_and_b32 s16, s50, 0xfff
    s_cmp_eq_u32 s16, 1
    s_mov_b32 s14, s13
    s_and_b32 s18, s10, 0x1f00
    s_lshr_b32 s18, s18, 8
    s_and_b32 s19, s10, 0xe000
    s_and_b32 s10, s10, 0xff
    s_mov_b32 s16, s10
    s_lshl_b32 s17, s16, s18
    s_cmp_ge_u32 s14, s17
    s_lshr_b32 s16, s16, 1
    s_lshl_b32 s17, s16, s18
    s_cmp_ge_u32 s14, s17
    s_lshr_b32 s16, s16, 1
    s_lshl_b32 s17, s16, s18
    s_cmp_ge_u32 s14, s17
    s_lshr_b32 s16, s16, 1
    s_lshl_b32 s17, s16, s18
    s_cmp_ge_u32 s14, s17
    s_lshr_b32 s16, s16, 1
    s_lshl_b32 s17, s16, s18
    s_cmp_ge_u32 s14, s17
    s_lshr_b32 s16, s16, 1
    s_lshl_b32 s17, s16, s18
    s_cmp_ge_u32 s14, s17
    s_sub_u32 s17, s16, 1
    s_cmp_ge_u32 s16, 1
    s_cselect_b32 s25, s17, 0
    s_cmp_eq_u32 s19, 0
    s_cmp_eq_u32 s19, 0x2000
    s_mov_b32 s16, s3
    s_and_b32 s25, s25, s16
    s_lshl_b32 s25, s25, s18
    s_mul_hi_u32 s17, s25, s51
    s_mul_i32 s16, s25, s51
    s_mul_hi_u32 s63, s13, s51
    s_mul_i32 s62, s13, s51
    s_sub_u32 s62, s51, s62
    s_subb_u32 s63, 0, s63
    s_add_u32 s52, s52, s16
    s_addc_u32 s53, s53, s17
    s_sub_u32 s26, s26, s16
    s_subb_u32 s27, s27, s17
    s_cmp_eq_u32 s27, 0
    s_cselect_b32 s54, s26, -1
    s_mul_hi_u32 s17, s25, s66
    s_mul_i32 s16, s25, s66
    s_mul_hi_u32 s65, s13, s66
    s_mul_i32 s64, s13, s66
    s_sub_u32 s64, s66, s64
    s_subb_u32 s65, 0, s65
    s_add_u32 s56, s56, s16
    s_addc_u32 s57, s57, s17
    s_sub_u32 s60, s60, s16
    s_subb_u32 s61, s61, s17
    s_cmp_eq_u32 s61, 0
    s_cselect_b32 s58, s60, -1
    s_add_u32 s25, s25, 2
    s_cmp_eq_u32 s13, 0
    s_nop 1
    s_and_b32 s67, s50, 0x3fff
    s_cmp_eq_u32 s67, 1
    s_and_b32 s67, s5, 0xff
    s_cmp_eq_u32 s67, 3
    s_mov_b64 s[16:17], s[42:43]

// +0x808
    s_mov_b32 s18, 0xfffff000
    s_mov_b32 s19, 0x20000
    s_and_b32 s67, s50, 0x3fff
    s_cmp_eq_u32 s67, 1
    s_and_b32 s67, s5, 0xff
    s_cmp_eq_u32 s67, 3
    s_mov_b64 s[20:21], s[44:45]
    s_mov_b32 s22, 0xfffff000
    s_mov_b32 s23, 0x20000
    s_mul_i32 s70, 16, s3
    s_and_b32 s69, s50, 0xfff
    s_mul_hi_u32 s69, s70, s48
    s_mul_i32 s68, s70, s48
    s_lshl_b64 s[68:69], s[68:69], s8
    s_add_u32 s20, s20, s68
    s_addc_u32 s21, s21, s69
    s_and_b32 s69, s50, 0xfff
    s_mul_hi_u32 s69, s70, s46
    s_mul_i32 s68, s70, s46
    s_lshl_b64 s[68:69], s[68:69], s9
    s_add_u32 s16, s16, s68
    s_addc_u32 s17, s17, s69
    s_and_b32 s69, s50, 0xfff
    s_cmp_eq_u32 s69, 1
    s_and_b32 s67, s5, 0xff
    s_cmp_eq_u32 s67, 3
    s_mul_hi_u32 s69, s4, s49
    s_mul_i32 s68, s4, s49
    s_lshl_b64 s[68:69], s[68:69], s8
    s_add_u32 s20, s20, s68
    s_addc_u32 s21, s21, s69
    s_and_b32 s69, s50, 0xfff
    s_cmp_eq_u32 s69, 1
    s_and_b32 s67, s5, 0xff
    s_cmp_eq_u32 s67, 3
    s_mul_hi_u32 s69, s4, s47
    s_mul_i32 s68, s4, s47
    s_lshl_b64 s[68:69], s[68:69], s9
    s_add_u32 s16, s16, s68
    s_addc_u32 s17, s17, s69
    s_and_b32 s67, s50, 0xfff
    s_cmp_eq_u32 s67, 1

// +0x8e4
    v_accvgpr_write_b32 a0, 0
    v_accvgpr_write_b32 a1, 0
    v_accvgpr_write_b32 a2, 0
    v_accvgpr_write_b32 a3, 0
    s_cmp_eq_u32 s13, 0

// +0x908
    s_getpc_b64 s[68:69]
    s_add_i32 s70, 0x3d4, 4
    s_add_u32 s68, s68, s70
    s_addc_u32 s69, s69, 0
    s_and_b32 s13, 0x7f, s31
    s_mov_b32 s70, 32
    v_lshrrev_b32_e32 v26, 6, v40
    v_lshrrev_b32_e32 v26, 0, v26
    v_mul_lo_u32 v26, s70, v26
    s_nop 0
    v_readfirstlane_b32 s12, v26
    s_sub_i32 s12, s13, s12
    s_min_u32 s13, s70, s13
    s_and_b32 s68, s50, 0x8000
    s_cmp_lg_u32 s6, s7
    s_cmov_b32 s13, 0
    s_cmp_eq_u32 s13, 0
    s_mov_b32 s14, 0
    s_sub_i32 s68, 3, s25
    s_cmp_ge_i32 s68, 0
    s_mul_hi_u32 s69, s68, s51
    s_mul_i32 s68, s68, s51
    s_sub_u32 s68, s68, s62
    s_subb_u32 s69, s69, s63
    s_add_u32 s52, s52, s68
    s_addc_u32 s53, s53, s69
    s_sub_u32 s26, s26, s68
    s_subb_u32 s27, s27, s69
    s_cmp_eq_u32 s27, 0
    s_cselect_b32 s54, s26, -1
    s_sub_i32 s68, 3, s25
    s_cmp_ge_i32 s68, 0
    s_mul_hi_u32 s69, s68, s66
    s_mul_i32 s68, s68, s66
    s_sub_u32 s68, s68, s64
    s_subb_u32 s69, s69, s65
    s_add_u32 s56, s56, s68
    s_addc_u32 s57, s57, s69
    s_sub_u32 s60, s60, s68
    s_subb_u32 s61, s61, s69
    s_cmp_eq_u32 s61, 0
    s_cselect_b32 s58, s60, -1
