#include "../../../common_hip/gfx942_diagnostic.inc"

// Waves branch uniformly. Both traversal phases use the same code and exit
// through the same gate. Only wave 0 chooses a different conditioning chain.
diag_begin instruction_fetch_interference, 13
    s_load_dwordx4 s[8:11], s[0:1], 0
    v_readfirstlane_b32 s2, v0
    s_waitcnt lgkmcnt(0)
    s_lshr_b32 s2, s2, 6
    s_lshl_b32 s3, s2, 16       // wave tag and visit counter
    s_mov_b32 s12, 0            // conditioning phase
    s_mov_b32 s13, 1            // probe warm-up count
    s_getpc_b64 s[4:5]
.Lbase:
    s_cmp_lg_u32 s2, 0
    s_cbranch_scc1 .Lprobe
    s_lshl_b32 s14, s11, 16     // cold twin is 64 KiB past the primary
    s_branch .Lenter

.Lgate:
    s_cmp_lg_u32 s12, 0
    s_cbranch_scc1 .Ldone
    s_mov_b32 s12, 1
    s_mov_b32 s13, s10
    s_mov_b32 s14, 0
    s_barrier
    s_cmp_eq_u32 s2, 0
    s_cbranch_scc1 .Lenter
    s_cmp_eq_u32 s13, 0
    s_cbranch_scc1 .Ldone
    s_branch .Lprobe

.Lenter:
    s_add_u32 s6, s4, (.Lprimary0 - .Lbase)
    s_addc_u32 s7, s5, 0
    s_add_u32 s6, s6, s14
    s_addc_u32 s7, s7, 0
    s_setpc_b64 s[6:7]

// Use two nonadjacent code lines so a hot probe still demands instruction
// fetches. No polling, data requests or further synchronization in the loop.
    .org instruction_fetch_interference + 256
.Lprobe:
    s_add_u32 s3, s3, 1
    s_branch .Ltest
    .org instruction_fetch_interference + 384
.Ltest:
    s_sub_u32 s13, s13, 1
    s_cmp_lg_u32 s13, 0
    s_cbranch_scc1 .Lprobe
    s_branch .Lgate

.Ldone:
    s_mov_b64 exec, 1
    s_lshl_b32 s2, s2, 2
    v_mov_b32 v0, s2
    v_mov_b32 v1, s3
    global_store_dword v0, v1, s[8:9]
    s_waitcnt vmcnt(0)
    s_endpgm

// Each chain visits one 64-byte line per 4 KiB region in the same
// permutation. Varying the page offset spreads targets across cache sets.
// A tag executed in the first node distinguishes a visit to the cold twin.
.macro node chain, first, index, next, tag
    .org instruction_fetch_interference + (4096 * (\first + \index)) + (64 * \index)
.L\chain\()\index:
    .if \index == 0
        s_mov_b32 s15, \tag
        s_lshl_b32 s15, s15, 16
        s_add_u32 s3, s3, s15
    .endif
    s_add_u32 s3, s3, 1
    s_add_u32 s6, s4, (\next - .Lbase)
    s_addc_u32 s7, s5, 0
    s_setpc_b64 s[6:7]
    .p2alignl 6, 0xbf800000
.endm

.macro chain label, first, tag
    node \label, \first, 0,  .L\label\()9,  \tag
    node \label, \first, 1,  .L\label\()6,  \tag
    node \label, \first, 2,  .L\label\()12, \tag
    node \label, \first, 3,  .L\label\()10, \tag
    node \label, \first, 4,  .L\label\()13, \tag
    node \label, \first, 5,  .L\label\()8,  \tag
    node \label, \first, 6,  .L\label\()14, \tag
    node \label, \first, 7,  .Lgate,         \tag
    node \label, \first, 8,  .L\label\()15, \tag
    node \label, \first, 9,  .L\label\()3,  \tag
    node \label, \first, 10, .L\label\()2,  \tag
    node \label, \first, 11, .L\label\()4,  \tag
    node \label, \first, 12, .L\label\()5,  \tag
    node \label, \first, 13, .L\label\()7,  \tag
    node \label, \first, 14, .L\label\()11, \tag
    node \label, \first, 15, .L\label\()1,  \tag
.endm
chain primary, 1, 0
chain twin, 17, 1
diag_end instruction_fetch_interference, 16, 16, 4
.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - DIAG_META(instruction_fetch_interference, 16, 16, 4, 1024, DIAG_PTR(0), DIAG_INT(8), DIAG_INT(12))
...
.end_amdgpu_metadata
.section ".note.GNU-stack","",@progbits
