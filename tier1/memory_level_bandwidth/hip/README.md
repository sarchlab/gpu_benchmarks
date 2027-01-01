# Memory-level bandwidth on MI300X and MI355X

This benchmark measures logical read and write bandwidth with one working set
in each expected capacity range of MI300X (L2, MALL, HBM), at launched CU
counts from 1 to 304 on MI300X and 1 to 256 on MI355X. The hardware
observations below are for MI300X. MI355X validation is pending. Which level
serves a configuration depends on the configuration, not on the working set
alone:

- L2 attribution comes from measured hit rates (see the counter check). The
  transitions are not sharp: at 32 MiB, reads hit L2 88% of the time with 8
  workgroups and 72% with 304, so that point is served by a mix of levels.
- MALL versus HBM can be told apart only from timing. No counter on the
  measured VF separates MALL hits from HBM reads.
- `write` with `cache_policy=device_scope` writes through L2 at every working
  set (see below), so it does not measure L2 bandwidth.

The per-CU vector L1 (32 KiB) is reached only with the default policy, when a
CU's share fits in it; single-CU L1 bandwidth is covered by
[`sustained_memory`](../../sustained_memory/hip/README.md).

## Kernel

Each workgroup has four waves (256 work-items). The kernel reserves all
LDS on one CU (64 KiB on gfx942, 160 KiB on gfx950), so at most one
workgroup fits on that CU. The `workgroups` value is
therefore the number of CUs offered work at launch; how many stay busy is
discussed below. The even split across XCDs assumes the default
round-robin workgroup dispatch of an unpartitioned (SPX) 8-XCD MI300X, under
which 8 workgroups place one CU on each XCD. A single workgroup runs on one
XCD, so only that XCD's 4 MiB L2 holds its data. The kernel does not read its
XCD ID, so this placement is not verified here. The per-XCD L2 share below
depends on it.

The working set is divided into 1 KiB slabs, and the slabs are split across
the `workgroups × 4` waves in contiguous ranges. The first
`slabs mod waves` waves take one extra slab, so ranges differ by at most one
slab per sweep. At small working sets and high CU counts this difference is a
large share of each range: at 2 MiB and 304 workgroups, 832 waves own 2 slabs
and 384 own 1. Waves with fewer slabs finish first, so fewer CUs stay busy
late in the dispatch. Each `global_load_dwordx4` or
`global_store_dwordx4` covers one slab (64 lanes × 16 B). The wave then
advances one slab and wraps at the end of its own range. One sweep visits each
slab of the range once. A wave issues `sweeps × its slab count` instructions,
with `s_waitcnt vmcnt(0)` after every `burst` instructions and once more at the
end.

The `default` policy issues the payload accesses with no cache bits (temporal,
wave scope), so loads may hit the CU's vector L1. The `device_scope` policy
sets `sc1`, which on gfx942 makes the access device scope. Its effect depends
on the operation (counter evidence is in the counter check below):

- `read`: loads miss the vector L1 and are served from L2 or beyond.
- `write`: stores write through the vector L1 under either policy, so `sc1`
  does not change L1 for them. It makes them write through L2 instead: every
  store reaches the fabric, whatever the working set. `write` with
  `device_scope` therefore measures write-through bandwidth to MALL/HBM, not
  L2.

The checksum store always uses the default policy.

Loads keep one destination register group per in-flight instruction. Each
lane's checksum adds the last value loaded into each group, and is stored
after the final wait. Stores write a fixed per-lane pattern. With verification
on, the host checks the whole buffer and each lane's checksum, plus guard words
after both buffers.

## Parameters

| Parameter | Values | Meaning |
|---|---|---|
| `passes` (scaling) | 1, 4 | Passes in one dispatch; each pass is `k` sweeps |
| `operation` | read, write | dwordx4 loads or stores |
| `cache_policy` | default, device_scope | Payload accesses without cache bits, or with `sc1` |
| `workgroups` | 1, 32, 64, 128, 304 (256 on gfx950) | Active CUs |
| `working_set_mib` | 8 (L2), 128 (MALL), 320 (HBM) | Total bytes swept by all waves |
| `burst` | 8, 32 | Instructions between `vmcnt(0)` waits |

One pass is `k = ceil(128 MiB / W)` sweeps, so every pass moves at least
128 MiB in total and `t(4) − t(1)` stays well above launch noise even at L2
bandwidth. The kernel receives `sweeps = passes × k`. The output reports
`sweeps_per_pass` (k), `sweeps` and `payload_bytes_moved` (`sweeps × W`).

The compact and full calibration plans both have all 240 configurations, on
either device. The runner rejects grids exceeding the CU count.

Earlier plans swept 15 working sets from 2 to 512 MiB, nine workgroup counts
and three pass counts, 3,240 configurations in total. The program still accepts
those values (workgroups 8, 96, 160 and 224, passes 2, and working sets 2, 4,
16, 24, 32, 48, 64, 96, 192, 256, 384 and 512 MiB) through `BENCH_PARAM_*`,
for example to locate the transition between two levels.

One working set per level is enough for its bandwidth. On an MI300X VF (five
processes per configuration, 1680 MHz limits), bandwidth over the 40
combinations of the other parameters differed from the chosen set by:

| Level | Chosen | Other | Median | 90th percentile |
|---|---:|---:|---:|---:|
| L2 | 8 MiB | 4 MiB | 1.4% | 20.7% |
| MALL | 128 MiB | 64 MiB | 1.0% | 5.2% |
| HBM | 320 MiB | 384 MiB | 0.9% | 3.3% |
| HBM | 320 MiB | 512 MiB | 1.7% | 5.2% |

L2 has the largest differences. One workgroup uses a single 4 MiB L2, so its
reads hit at 4 MiB and miss at 8 MiB.

When `vector_add_warmup` is on, the suite's vector-add warmer runs before the
timed dispatch. It is intended to raise the clock and evict prior data, so that
pass 1 starts cold; this benchmark does not verify the cache state it leaves.
The timed bracket contains only the kernel launch.

## Analysis

When the warmer runs, pass 1 is intended to include a cold fill. A marginal
logical bandwidth comes from the difference between 4 passes and 1 pass:

```
BW = k × W × (4 − 1) / (t(4) − t(1))
```

where `W` is the working set in bytes, `k` is the sweeps per pass and `t(n)`
is the kernel time for `n` passes. The bytes are instruction payload, counted
whether they hit or miss. The difference cancels costs common to both runs,
such as the launch and any initial transient (a cold first pass), only to the
extent that those costs are equal in the 1-pass and 4-pass runs. Two
differences are not cancelled exactly. The `sweeps × slabs` instructions per
wave need not divide by `burst`, so the guarded tail after the last full tile
can differ in length between 1 and 4 passes. And write-back of dirty lines
after the last store is not verified to cost the same in both runs; any
write-back that outlasts the kernel is outside the measured time.

The working sets fall in these capacities:

| Level | Capacity | Notes |
|---|---|---|
| Vector L1 | 32 KiB per CU | Reached only with `default`, when `W / workgroups` fits |
| L2 | 4 MiB per XCD, 32 MiB in total | With 8 or more workgroups each XCD holds `W / 8`; one workgroup uses one XCD's 4 MiB |
| MALL (Infinity Cache) | 256 MiB | Shared by all XCDs |
| HBM | | Beyond 256 MiB |

These levels are what the sizes were chosen for, not something this
benchmark measures. Where each knee falls depends on placement, replacement
and address interleaving.

## Counter check

A `rocprofv3 --pmc` sweep on an MI300X VF (read, burst 32, 2 passes; 1, 8 and
304 workgroups; 2–512 MiB; both policies; plus a write subset) showed:

- `read`, vector L1: the L1 forwards to L2 per 128-byte line
  (`TCP_TCC_READ_REQ` is half the 64-byte `TCP_TOTAL_CACHE_ACCESSES` when
  nothing hits). With `default`, 304 workgroups and up to 8 MiB (at most
  27 KiB per CU), about 1% of lines go to L2. With `device_scope`, every line
  goes to L2 at every size: loads miss the vector L1.
- `read`, L2 hit rate (`TCC_HIT / (TCC_HIT + TCC_MISS)`), either policy: one
  workgroup hits at 4 MiB (98%) and not at 8 MiB (0%); 8 workgroups hit at 32
  MiB (88%) and not at 64 MiB (0%); 304 workgroups hit 72% at 32 MiB and under
  1% at 64 MiB.
- `write`: every store reaches L2 under both policies (`TCP_TCC_WRITE_REQ`
  equals the accesses). With `device_scope`, the L2 hit rate is 0% and every
  store also goes to the fabric (`TCC_EA0_WRREQ`), even at 2 MiB: L2 is write
  through. With `default`, writes at 2 MiB hit L2 at 99.6%.
- This VF exposes no MALL counter. `TCC_EA0_RDREQ_DRAM` equals
  `TCC_EA0_RDREQ` in every configuration, so it does not separate MALL hits
  from HBM reads. The MALL knee is visible only in timing.

These results come from one VF and one ROCm version. Re-check the level that
serves each configuration with hardware counters before reading a bandwidth
as that level's.

## Clock

The first reference campaign (7 repetitions of the earlier 3,240
configurations, through `scripts/collect_rocm.py`) held the GFX clock limits at 1680/1680 MHz
throughout. Its 5-second clock samples, 1719 of them across eight GFX
domains, read 136 to 1391 MHz (median 798) and never reached the 1680 MHz cap.
The kernels last microseconds to milliseconds, so the samples most likely
fall in idle gaps between processes. They do not show the clock during a
timed kernel, either above or below the cap.

## Running

The example targets MI300X. For MI355X export `GPUBENCH_ARCH=gfx950`
before building and set `BENCH_PARAM_workgroups=256` for the largest grid.
Clean the build before changing architectures.

```bash
make PLATFORM=rocm
BENCH_PARAM_operation=read BENCH_PARAM_cache_policy=device_scope \
BENCH_PARAM_workgroups=304 BENCH_PARAM_working_set_mib=320 \
BENCH_PARAM_burst=32 BENCH_PARAM_passes=4 ./memory_level_bandwidth
```

`make check-isa` checks each of the eight code objects' timed tile, guarded
tail, drains, cache bits and the LDS sizes in the descriptor and metadata.
