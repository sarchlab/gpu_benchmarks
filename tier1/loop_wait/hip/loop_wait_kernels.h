/**
 * loop_wait_kernels.h
 *
 * The kernel set of the loop_wait benchmark, shared by the hand-written
 * kernels (loop_wait_kernels.S, which the assembler runs through the C
 * preprocessor) and the host program (loop_wait.hip). It holds preprocessor
 * definitions only, so both languages can include it and neither repeats a
 * list.
 *
 * The eight VALU instructions, their operands and the kernel scaffolding come
 * from gfx942_loop_kernels.h, which instruction_cost shares.
 */

#ifndef LOOP_WAIT_KERNELS_H
#define LOOP_WAIT_KERNELS_H

#include "../../../common_hip/gfx942_loop_kernels.h"

/* The loop layouts: X(layout, a) for each, with the second argument passed
 * through. loop_wait_kernels.S has one lw_loop_<layout> macro per layout. */
#define LW_FOR_EACH_LAYOUT(X, a) \
    X(head_offset_8, a)          \
    X(head_offset_20, a)         \
    X(head_offset_28, a)         \
    X(head_offset_52, a)         \
    X(add_at_head, a)            \
    X(valu_before_branch, a)     \
    X(compiled, a)               \
    X(sgpr_at_head, a)           \
    X(sgpr_in_middle, a)

/* The numbers of VALU instructions per iteration that have a kernel per
 * layout and instruction: X(a, b, ops_per_iter) for each, with the first two
 * arguments passed through. Every layout needs at least two. */
#define LW_FOR_EACH_OPS_PER_ITER(X, a, b) \
    X(a, b, 2)                            \
    X(a, b, 4)                            \
    X(a, b, 8)                            \
    X(a, b, 16)

/* Diagnostic offsets from a 256-byte-aligned anchor. */
#define LW_FOR_EACH_ENTRY_OFFSET(X) \
    X(0) X(4) X(8) X(12) X(16) X(20) X(24) X(28) \
    X(32) X(36) X(40) X(44) X(48) X(52) X(56) X(60) \
    X(64) X(68) X(72) X(76) X(80) X(84) X(88) X(92) \
    X(96) X(100) X(104) X(108) X(112) X(116) X(120) X(124) \
    X(128) X(132) X(136) X(140) X(144) X(148) X(152) X(156) \
    X(160) X(164) X(168) X(172) X(176) X(180) X(184) X(188) \
    X(192) X(196) X(200) X(204) X(208) X(212) X(216) X(220) \
    X(224) X(228) X(232) X(236) X(240) X(244) X(248) X(252) \
    X(256)

#endif /* LOOP_WAIT_KERNELS_H */
