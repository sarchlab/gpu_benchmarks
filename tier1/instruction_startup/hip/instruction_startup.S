.amdhsa_code_object_version 6

.macro empty_entry name
.globl \name
.protected \name
.type \name,@function
\name:
    s_endpgm
.size \name, .-\name
.endm

.text
.p2alignl 12, 0xbf800000
empty_entry instruction_startup_target
.org instruction_startup_target + 2048
empty_entry instruction_startup_same_region
.org instruction_startup_target + 2097152
empty_entry instruction_startup_different_region

.macro descriptor name
.p2align 6
.amdhsa_kernel \name
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 0
    .amdhsa_user_sgpr_kernarg_segment_ptr 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 0
    .amdhsa_accum_offset 4
    .amdhsa_next_free_sgpr 0
.end_amdhsa_kernel
.endm

.section .rodata,"a",@progbits
descriptor instruction_startup_target
descriptor instruction_startup_same_region
descriptor instruction_startup_different_region

.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: instruction_startup_target
    .symbol: instruction_startup_target.kd
    .kernarg_segment_size: 0
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 0
    .vgpr_count: 0
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
  - .name: instruction_startup_same_region
    .symbol: instruction_startup_same_region.kd
    .kernarg_segment_size: 0
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 0
    .vgpr_count: 0
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
  - .name: instruction_startup_different_region
    .symbol: instruction_startup_different_region.kd
    .kernarg_segment_size: 0
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 0
    .vgpr_count: 0
    .agpr_count: 0
    .wavefront_size: 64
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 1
...
.end_amdgpu_metadata
.section ".note.GNU-stack","",@progbits
