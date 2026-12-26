# Instruction page chase

One wave follows the same shuffled chain of **64** distinct 64-byte nodes in
every gfx942 variant. Each node keeps its offset within a 4 KiB region and its
position in the traversal order. Only the choice of occupied region changes.
The prologue and pass gate occupy a separate common entry region, and the
output is the total number of node visits.

| Parameter | Meaning |
|---|---|
| `code_regions` | Number of occupied 4 KiB virtual regions, 1–64 |
| `region_spacing_bytes` | 4 KiB and 64 KiB distance between occupied regions |
| `passes` | 1, 2, 4 or 8 complete traversals with no intermediate dispatch |
| `vector_add_warmup` | Standard clock warmer, before the chase |

The linked ELF layout spans up to approximately 4 MiB at 64 KiB spacing.
Executable virtual mappings can cover multiple regions with a single page.
Keeping low address offsets fixed controls one input to instruction-cache
indexing while higher address bits, prefetch and lower-cache locality can
change. Compare timings with L1I and downstream instruction-fetch counters
from separate runs. Page count sensitivity is a translation hypothesis to
test against these controls.

```sh
make PLATFORM=rocm all check-isa
BENCH_PARAM_code_regions=32 BENCH_PARAM_region_spacing_bytes=65536 BENCH_PARAM_passes=4 \
  rocprofv3 --kernel-trace -f csv -d trace -- ./instruction_page_chase
```

The example above is a legacy profiler check. For
[AMD calibration](../../../docs/amd_wave_clock.md) use the clocked target
duration across five independent repetitions.

For the profiler check, use the matching kernel trace duration. Plot one-pass time and the slope of time versus passes
at each footprint. The first includes launch and cold work. The slope
estimates the cost of another 64-node traversal, including loop-gate work.
Differences between them can help isolate effects that do not recur on
later passes.
