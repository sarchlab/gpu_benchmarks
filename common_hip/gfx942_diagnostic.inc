// gfx942 launch ABI. The workgroup id is s2 and the local thread id is v0.
.amdhsa_code_object_version 6
.macro diag_begin name, alignment=8
    .text
    .p2alignl \alignment, 0xbf800000
    .globl \name
    .protected \name
    .type \name,@function
\name:
.endm

.macro diag_end name, bytes, sgprs, vgprs
    .size \name, .-\name
    .section .rodata,"a",@progbits
    .p2align 6
    .amdhsa_kernel \name
        .amdhsa_group_segment_fixed_size 0
        .amdhsa_private_segment_fixed_size 0
        .amdhsa_kernarg_size \bytes
        .amdhsa_user_sgpr_kernarg_segment_ptr 1
        .amdhsa_system_sgpr_workgroup_id_x 1
        .amdhsa_system_vgpr_workitem_id 0
        .amdhsa_next_free_vgpr \vgprs
        .amdhsa_accum_offset \vgprs
        .amdhsa_next_free_sgpr \sgprs
    .end_amdhsa_kernel
.endm

#define DIAG_PTR(O) { .offset: O, .size: 8, .value_kind: global_buffer, .address_space: global }
#define DIAG_INT(O) { .offset: O, .size: 4, .value_kind: by_value }
#define DIAG_META(K, SIZE, S, V, WG, ...)                               \
    { .name: K, .symbol: K.kd, .args: [ __VA_ARGS__ ],                   \
      .kernarg_segment_size: SIZE, .kernarg_segment_align: 8,              \
      .group_segment_fixed_size: 0, .private_segment_fixed_size: 0,        \
      .sgpr_count: S, .vgpr_count: V, .agpr_count: 0, .wavefront_size: 64, \
      .max_flat_workgroup_size: WG, .uniform_work_group_size: 1 }
