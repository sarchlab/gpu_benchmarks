# Repeated instruction fetch across 4 KiB boundaries on gfx942

Each dispatch runs one 64-lane wave. The scaling parameter `body_instructions` is the number of real, four-byte `v_add_u32_e32` instructions executed per iteration. They rotate over v0–v7, initially set to the lane ID. The trip count, 100 or 1000, is a **runtime** argument to the same compiled kernel. There are no barriers, loads, or stores inside the loop.

The sweep takes each power of two from 1 through 32768 and its successor, plus 384 and 385. This yields 33 distinct body lengths and 99 linked kernels (three placements per length). The manifest has 198 points, with six series for the three body addresses and two trip counts. One benchmark run dispatches its selected kernel twice in succession.

| First add address modulo 4096 | Last add fitting in starting region | First add in next region |
|---:|---:|---:|
| 3584 | 128 | 129 |
| 3072 | 256 | 257 |
| 2560 | 384 | 385 |

The entry is always 256 bytes before the first add. The preheader loads the trip count and output pointer, initializes the registers, and skips padding to reach `s_getpc_b64`. That instruction saves the full address of the next instruction, the first add. With the first add at `body`, loop control starts at `body + 4 * body_instructions`:

| Offset from loop control start | Instruction | Function |
|---:|---|---|
| +0 | `s_sub_u32` | Decrement the trip count |
| +4 | `s_cmp_lg_u32` | Test remaining iterations |
| +8 | `s_cbranch_scc0` | On the final iteration, exit past the back edge |
| +12 | `s_setpc_b64` | Resume at the saved first-add address |

Here `body` denotes the PC of the first add. The full-address back edge handles even the 128 KiB bodies. The back edge executes on all but the last iteration. Control or epilogue instructions can cross the boundary before any payload add does; report their PCs separately. After the loop each lane writes v0 once. Outside the timed interval the host checks both dispatches' disjoint outputs against `lane_id + iterations * ceil(body_instructions / 8)`.

Build with `make PLATFORM=rocm all check-isa`. The linked-image check verifies all 99 symbols and metadata, decodes every payload instruction and the control tail, and compares bytes across placements. Run, for example:

```sh
BENCH_PARAM_body_offset_bytes=3584 BENCH_PARAM_iterations=1000 ./code_fetch_loop 129
```

`BENCH_PARAM_body_instructions` overrides the positional count. Defaults are one add, offset 3584, 100 trips, and no vector-add warmer. An explicit `BENCH_PARAM_vector_add_warmup=true` runs the standard warmer before the dispatch pair. No event, host wait, or intervening kernel separates the two launches. Both result buffers are initialized before the timer. The reported JSON time covers the pair; profiler kernel timestamps separate the dispatches.

For the full timing sweep, use `rocprofv3 --kernel-trace` with separate output directories for each point and repetition. This records both dispatch durations without collecting counters or per-instruction traces. For example, the following runs every declared point once from this directory:

```sh
for count in 1 2 3 4 5 8 9 16 17 32 33 64 65 128 129 256 257 384 385 \
             512 513 1024 1025 2048 2049 4096 4097 8192 8193 16384 16385 32768 32769; do
  for offset in 3584 3072 2560; do
    for trips in 100 1000; do
      BENCH_PARAM_body_offset_bytes="$offset" BENCH_PARAM_iterations="$trips" \
        rocprofv3 --kernel-trace -f csv -d "timings/n$count-o$offset-i$trips" \
        -- ./code_fetch_loop "$count"
    done
  done
done
```

Use the two rows for the selected probe symbol in dispatch order; other runtime work can appear in the trace. For fixed placement, body length, and dispatch ordinal, subtract durations at 100 and 1000 trips and divide by 900 to estimate the incremental time per iteration. Compare against the matched layout at the same length and the [straight-line benchmark](../../code_fetch_boundary/hip/README.md). Repeating the timing sweep in fresh processes provides samples of run-to-run variance. Per-instruction ATT can target a selected short loop if a particular transition needs investigation.
