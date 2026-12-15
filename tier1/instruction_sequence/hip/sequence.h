#pragma once
#include "../../../common_hip/gfx942_loop_kernels.h"

#define SEQ_LDS_BYTES 4096

// Each pair has one expected uint32 increment and one LDS allocation.
#define SEQ_PAIRS(X) \
    X(valu_valu,   7, 0) \
    X(valu_salu,   1, 0) \
    X(valu_branch, 1, 0) \
    X(salu_valu,   1, 0) \
    X(salu_branch, 1, 0) \
    X(valu_vmem,  -1, 0) \
    X(valu_lds,    7, SEQ_LDS_BYTES) \
    X(firstlane,   4, 0)
#define SEQ_GAPS(X, P, L) \
    X(P, L, 0) X(P, L, 1) X(P, L, 2) X(P, L, 3) \
    X(P, L, 4) X(P, L, 8) X(P, L, 16) X(P, L, 64)
