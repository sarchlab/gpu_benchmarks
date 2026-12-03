# Instruction fetch across a 4 KiB boundary on gfx942

The benchmark launches one wave of 64 lanes twice on the same stream. Both dispatches run the selected 2 KiB assembly kernel. The first seven instructions initialize registers from the work-item ID, 504 integer adds rotate over eight registers, and instruction 512 is `s_endpgm`. The body has no data accesses, branches, or register spills. The three kernels have identical instructions and operands. Padding before each kernel controls its virtual address and never executes.

| Entry offset (bytes) | Kernel | Location of first instruction on the next 4 KiB boundary |
|---:|---|---|
| 1024 | `ifetch_400` | Entire body fits in one 4 KiB region |
| 3072 | `ifetch_c00` | Instruction 257 |
| 3584 | `ifetch_e00` | Instruction 129 |

Build and check the linked code object with `make PLATFORM=rocm all check-isa`. The check verifies each entry's low 12 bits, executable segment alignment, symbol size, exact instruction sequence, and byte identity across layouts. The ELF loader preserves offsets within the aligned segment. For a trace, the loaded PC is the profiler's code-object load delta plus the instruction's ELF virtual address.

```sh
BENCH_PARAM_vector_add_warmup=false ./code_fetch_boundary 3072
```

The event and host times in the JSON describe the **dispatch pair**. Each invocation selects one layout and puts no event, synchronization, or other kernel between the launches. The standard vector-add warmer, when enabled, runs before the pair. The first dispatch is the first execution of this kernel in this process. Whether the second dispatch reuses a particular CU or its instruction cache is hardware-dependent.

Use `rocprofv3 --kernel-trace` for individual dispatch times. To collect per-wave instruction timing for dispatches 1 and 2 in separate fresh processes:

```sh
for iteration in 1 2; do
  BENCH_PARAM_vector_add_warmup=false rocprofv3 --att --att-target-cu 0 \
    --kernel-include-regex ifetch_c00 --kernel-iteration-range "$iteration" \
    -d "att-c00-$iteration" -- ./code_fetch_boundary 3072
done
```

A single wave may land outside the selected CU. Check that the decoded trace contains all 512 instructions and try another target CU or repeat the run if necessary. Compare the interval from the preceding add to instruction 257 or 129 with neighboring adds and with the same instruction ordinal in the other layouts. Compare both dispatches separately, record the traced CU, and retain repeats. An idle interval that moves with the address boundary supports a layout-dependent cost; instruction timing alone cannot identify which fetch or translation resource caused it.
