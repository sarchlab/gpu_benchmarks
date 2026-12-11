# Memory-level bandwidth on MI300X

This benchmark measures how much read or write bandwidth a memory level
sustains as the number of active CUs grows. The level is selected by the
working-set size.

## Kernel

Each workgroup has four waves (256 work-items). It declares the full 64 KiB of
LDS, so at most one workgroup fits on a CU. The `workgroups` values 8, 32, 64,
152 and 304 therefore set the number of active CUs. The even split across
XCDs assumes the default round-robin workgroup dispatch of an unpartitioned
(SPX) 8-XCD MI300X, under which 8 workgroups place one CU on each XCD. The
kernel does not read its XCD ID, so this placement is not verified here. The
per-XCD L2 share below depends on it.

The working set is divided into 1 KiB slabs, and the slabs are split across
the `workgroups × 4` waves in contiguous ranges. The first
`slabs mod waves` waves take one extra slab. Each `global_load_dwordx4` or
`global_store_dwordx4` covers one slab (64 lanes × 16 B). The wave then
advances one slab and wraps at the end of its own range. A wave issues
`passes × its slab count` instructions, with `s_waitcnt vmcnt(0)` after every
`burst` instructions and once more at the end. Accesses use the default
(temporal) cache policy.

Loads keep one destination register group per in-flight instruction. Each
lane's checksum adds the last value loaded into each group, and is stored
after the final wait. Stores write a fixed per-lane pattern. With verification
on, the host checks the whole buffer and each lane's checksum, plus guard words
after both buffers.

## Parameters

| Parameter | Values | Meaning |
|---|---|---|
| `passes` (scaling) | 1, 2, 4 | Sweeps of each wave's range in one dispatch |
| `operation` | read, write | dwordx4 loads or stores |
| `workgroups` | 8, 32, 64, 152, 304 | Active CUs |
| `working_set_mib` | 24, 64, 128, 192, 384, 512 | Total bytes swept by all waves |
| `burst` | 8, 32 | Instructions between `vmcnt(0)` waits |

Every combination is valid; the sweep has 360 configurations.

The suite's vector-add warmer runs before the timed dispatch. Its last pass
evicts the last-level cache, so pass 1 starts cold. The timed bracket contains
only the kernel launch.

## Analysis

The warmer is meant to leave the working set out of cache, so pass 1
includes a cold fill. A marginal logical bandwidth comes from the
difference between 4 and 2 passes:

```
BW = W × (4 − 2) / (t(4) − t(2))
```

where `W` is the working set in bytes and `t(n)` is the kernel time for
`n` passes. The bytes are instruction payload, counted whether they hit or
miss. The difference cancels costs common to both runs, such as the launch
and the cold first pass, to the extent they really are equal. Two
differences are not cancelled exactly. The `passes × slabs` instructions per
wave rarely divide by `burst`, so the guarded tail after the last full tile
can differ in length between 2 and 4 passes. And write-back of dirty lines
after the last store is not verified to cost the same in both runs; any
write-back that outlasts the kernel is outside the measured time.

The working sets were chosen to land in these levels:

| Working set | Intended level |
|---|---|
| 24 MiB | L2 (8 × 4 MiB; each XCD's workgroups own about 3 MiB) |
| 64, 128, 192 MiB | MALL (256 MiB Infinity Cache) |
| 384, 512 MiB | HBM |

These levels are what the sizes were chosen for, not something this benchmark
measures. In particular, 24 MiB fits in L2 only if each XCD's share stays below
4 MiB, and the MALL point where data spills depends on address interleaving.
Confirm the level that actually serves each configuration with hardware
counters (for example L2 hit rate and MALL/HBM traffic from `rocprofv3
--pmc`) before reading a bandwidth as that level's.

## Running

```bash
make PLATFORM=rocm
BENCH_PARAM_operation=read BENCH_PARAM_workgroups=304 \
BENCH_PARAM_working_set_mib=512 BENCH_PARAM_burst=32 BENCH_PARAM_passes=4 \
  ./memory_level_bandwidth
```

`make check-isa` checks each code object's timed tile, guarded tail, drains
and cache policy.
