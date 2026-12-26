# Paired L2 placement probe

Measure one dependent non-temporal read chain on gfx942 at two backing
offsets. Both windows are selected by a separate short trial at 128 bases.
The labels `fast` and `slow` describe that selection. The timed curves can
overlap, especially at smaller counts. This companion leaves the original
[216 cases](../../l2_index_probe/hip/README.md) unchanged.

## Run

```sh
make PLATFORM=rocm all check-isa
BENCH_PARAM_layout=tile_shifted BENCH_PARAM_placement=slow BENCH_PARAM_base_count=65 \
  rocprofv3 --kernel-trace --output-format csv -- ./l2_index_placement
```

A standard invocation emits one timed kernel record. Defaults are `tile`,
`fast`, 56 bases, `pattern=xor`, and `vector_add_warmup=false`. For a paired
sweep, run a fresh process for each layout and repetition, choosing a seed
for each process. Leave base count and placement unset for this mode.

```sh
BENCH_PARAM_layout=tile rocprofv3 --kernel-trace --output-format csv -- \
  ./l2_index_placement --sweep 1
```

The explicit sweep shuffles 56–80, 96, 112 and 128 bases and randomizes
which window runs first in each pair. It emits 56 target records in launch
order and one summary. The two layouts together give 112 points. Each
repetition samples a fresh allocation. Separate single-point invocations
do not share the same allocation.

## Selection and timing

One live 128 MiB HIP VMM handle supplies 32 candidate windows. For slot
`s`, map the entire handle at `va - s * 2 MiB`. The target `va` stays
64 MiB aligned and fixed within the process. Before unmapping, write
distinct markers every 2 MiB and check them after rebinding. The slot
is an offset in this handle. Neither it nor the VA identifies a physical
page or predicts the best slot after reallocation.

Each candidate gets three 32,769-step trials at 128 bases for the selected
layout. The sweep skips both the full clock warmer and the short scout
passes by default. With `BENCH_PARAM_vector_add_warmup=true`, the first
trial of each group of 32 starts with a full clock warmer and the other
scouts use two passes over the same scratch data. The minimum
and maximum median host launch-to-sync times select both slots before
any formal targets. Stderr records the scout times and choice. A gap below
45 reference cycles per load (1.68 cycles/ns) produces a warning and
`scout_separated=false`. All requested results are still emitted.
Keep these outcomes when reporting how often selection succeeds.

The scout has its own symbol, `l2_index_scout`, assembled from the same
source. The standard reference exporter matches only `l2_index_probe`.
For each target, run the warmer if enabled, upload a fresh
64 MiB image in ascending 2 MiB chunks, then time exactly one dispatch.
Divide the target's [clocked duration](../../../docs/amd_wave_clock.md)
by **65,537** for ns/load. Exclude scouting, remaps, copying and warming. Collect
TCC counters in a separate run. Compare medians over five independent
processes and preserve each run's slot and VA alongside the raw trace.

Both placements use the [same XOR ring](../../l2_index_probe/hip/ring.h).
For each line `j = 0..31`, visit `i = 0..base_count-1` in order, then
advance the line. The byte offset is
`shift + 4096 * (64*i + floor(i/2)) + 128*j`, starting at `shift`
(0 for `tile` or 131,072 for `tile_shifted`). One lane in one workgroup
runs the unchanged kernel. The host checks the final offset and sum
modulo 2^32. Timing includes compulsory accesses and loop overhead.
