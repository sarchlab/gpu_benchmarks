# Paired-address vector TLB probe (MI300X)

One active lane in one gfx942 wave follows a dependent chain of dword byte offsets.
For each candidate boundary size `P`, compare two chains with `N` address pairs.
Both perform `A → B → next A` and both put B exactly 128 bytes after A. The
timed kernel uses the same five-instruction VMEM loop as
[cache_latency_vector](../../cache_latency_vector/hip/README.md).

| Layout | Position of B in its 2P region | Number of distinct P-sized regions touched |
| --- | --- | --- |
| within | P/2 or 3P/2 | N |
| cross | P | 2N |

The virtual base is aligned to **2P** after allocation. In the cross layout
each pair straddles an odd multiple of P, so it stays within one 2P region.
In the within layout each pair straddles an odd multiple of P/2. For smaller
power-of-two regions (at most P/2) *both* layouts cross that boundary. This
control lets a sweep distinguish adjacent candidate sizes.

The host shuffles a pool of `N + ceil(N/2)` distinct 2P regions, takes the
first N in that shuffled order, and chooses the half for each within pair.
Both layouts use the same selected regions and visit order for a given seed
and build. Changing the seed changes the subset and the order. The allocation
reserves the pool span plus up to 2P−1 bytes for alignment; only two dwords
per selected region are linked by the separate setup kernel. The aligned
virtual base and reserved pool span are printed to stderr. The 32-bit offsets
support a pool span up to 4 GiB. All combinations in params.json fit.

## Run and profile

```sh
make PLATFORM=rocm check-isa
export BENCH_PARAM_boundary_bytes=65536 BENCH_PARAM_num_pairs=64 BENCH_PARAM_rng_seed=42
export BENCH_PARAM_vector_add_warmup=false
for layout in within cross; do
    for laps in 8 128; do
        BENCH_PARAM_layout=$layout BENCH_PARAM_measure_laps=$laps \
        rocprofv3 --pmc TCP_UTCL1_TRANSLATION_MISS_sum \
          --kernel-include-regex 'vector_pointer_chase_kernel' \
          --output-format csv --output-directory "profile-$layout-$laps" \
          -- ./tlb_paired_chase
    done
done
```

`num_pairs` is the scaling parameter and can also be the positional argument.
The other parameters, defaults and sweep values are in [params.json](params.json).
The executable emits one HIP event time and one verified measured dispatch.
There is no chase primer. The standard vector-add warmer can be disabled for
counter sweeps. Keep its setting and the GPU clock policy fixed across both
lap counts, layouts and repetitions. Record the target's counter inventory
with `rocprofv3 --list-avail` and save raw CSVs per point and repetition.

Each dispatch runs exactly **2 × N × laps + 1** dependent loads. The final load
leaves an endpoint distinct from the start, checked against the host chain.
Take the target dispatch's counter total (e.g. the MISS row's Counter_Value
for vector_pointer_chase_kernel); the setup kernel and warmer are outside
this measurement. For a fixed P, N, seed and layout:

```text
steady misses/load = (misses_long − misses_short) / (2 × N × (laps_long − laps_short))
steady ns/load     = (gpu_ms_long − gpu_ms_short) × 1e6 / (2 × N × (laps_long − laps_short))
```

Use medians of repeated totals at each lap count and report seed sensitivity.
Differencing removes the common verification load and reduces first-lap and
fixed dispatch effects. Individual kernel totals include the initial traversal
and result store. Record the target-supported UTCL1 request and hit counters
in separate passes if necessary. Compute each counter's rate independently.

Plot steady misses/load versus N with within and cross overlaid for each P.
For an effective translation coverage P, the cross chain occupies twice as
many translations per lap. A sustained increase at a smaller N for cross
than for within supports that coverage and gives an effective capacity range.
Set indexing, replacement, page placement and mixed page sizes can broaden or
shift the rise. A timing step alone can also reflect data-cache conflicts.
Use per-level counters to attribute additional knees when available. These
observations measure translation behavior for this allocation and access
pattern; establishing physical PTE size or deeper TLB capacity requires
additional mapping or level-specific evidence.
