# Instruction fetch across a 4 KiB boundary on gfx942

The benchmark launches one wave of 64 lanes twice on the same stream. Both dispatches run the same straight-line assembly kernel. The scaling parameter `instruction_count` counts **every instruction the wave executes**, including seven register initializers, `instruction_count - 8` integer adds rotating over eight registers, and the final `s_endpgm`. Every instruction is four bytes. There are no data accesses, branches, or register spills. Each length has its own code ending at exactly that length.

The sweep covers 50 to 500 instructions in steps of 50, plus 127–130, 255–258 and 383–386. Three byte-identical copies of each length start at different offsets. Padding before each symbol never executes. This moves the first instruction on the next 4 KiB boundary without changing the instruction stream:

| Entry offset (bytes) | Last instruction that fits before the boundary | First instruction on the boundary |
|---:|---:|---:|
| 3584 (`0xe00`) | 128 | 129 |
| 3072 (`0xc00`) | 256 | 257 |
| 2560 (`0xa00`) | 384 | 385 |

For example, at offset 3584, a length of 128 ends just before the boundary, 129 puts `s_endpgm` on it, and 130 puts a vector add there. The longer lengths also give page-internal controls: e.g. at length 150 only the 3584-byte-offset kernel crosses a boundary.

Build and check the linked code object with `make PLATFORM=rocm all check-isa`. The check verifies all 66 symbols, entry offsets, executable segment alignment, lengths, exact instruction sequences, and byte identity across the layouts for each length. For a trace, the loaded PC is the profiler's code-object load delta plus the instruction's ELF virtual address.

```sh
BENCH_PARAM_entry_offset_bytes=3072 BENCH_PARAM_vector_add_warmup=false ./code_fetch_boundary 300
```

The positional argument sets the instruction count; `BENCH_PARAM_instruction_count` overrides it. Defaults are 50 instructions and a 3584-byte entry offset. The event and host times in the JSON describe the **dispatch pair**. No event, synchronization, or other kernel is inserted between the launches. The vector-add warmer defaults to off for both direct runs and the 66-point harness sweep. Set `BENCH_PARAM_vector_add_warmup=true` or use the suite-wide `--vector-add-warmup true` to warm before the pair. This measurement control applies to every point without creating another series. The first dispatch is the first execution of this kernel in this process. Reuse of a particular CU or its instruction cache on the second dispatch is hardware-dependent.

Use `rocprofv3 --kernel-trace` for individual dispatch times. To collect per-wave instruction timing for dispatches 1 and 2 in separate fresh processes:

```sh
for iteration in 1 2; do
  BENCH_PARAM_entry_offset_bytes=3072 BENCH_PARAM_vector_add_warmup=false \
    rocprofv3 --att --att-target-cu 0 --kernel-include-regex 'ifetch_c00_n300$' \
    --kernel-iteration-range "$iteration" -d "att-c00-n300-$iteration" \
    -- ./code_fetch_boundary 300
done
```

A single wave may land outside the selected CU. Check that the decoded trace contains the requested number of instructions and try another target CU or repeat the run if necessary. Compare the interval before the boundary instruction with its neighbors and the same instruction ordinal in the other layouts. Compare the two dispatches separately, record the traced CU, and retain repeats. An idle interval that moves with the address boundary supports a layout-dependent cost; instruction timing alone cannot identify which fetch or translation resource caused it.
