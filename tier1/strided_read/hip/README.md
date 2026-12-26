# Strided access on MI300X

Set `BENCH_PARAM_vector_add_warmup=true` to run the untimed vector-add warmer before the target. The default is false.

One workgroup of 1–16 wave64 wavefronts repeatedly loads one 4-byte word per lane.
Each wave reuses the same 64 logical addresses. Each iteration issues one load,
updates the scalar loop counter, waits for the load and adds its result. There
is no primer. Input uploads occur before the measured dispatch.

| Environment parameter (prefix `BENCH_PARAM_`) | Values |
|---|---|
| `reads_per_lane` (scaling) | 1, 8, 64, 512 (default) |
| `num_waves` | 1 (default), 2, 4, 8, 16 |
| `lane_stride_bytes` (logical, before address swizzle) | 0, 4 (default), multiples of 4 through 256, 1024, 2048, 4096, 16384, 524288 |
| `cache_policy` | T (default), NT |
| `load_mode` | global (default), buffer |
| `cache_swizzle` (buffer descriptor bit 62) | off (default), on |
| `address_swizzle` (buffer descriptor bit 63) | off (default), on |

Global mode uses two disabled swizzle flags. The full sweep measures this baseline
and the four buffer configurations for both T and NT (14,000 timing points).
For a fixed policy all four buffer configurations execute the same machine code.
The host changes the descriptor bits before the dispatch.

## Addressing and verification

Global and linear buffer loads read byte offset `lane * lane_stride_bytes`.
For buffer loads, the VGPR contains a record index. Both swizzle flags are
independent. The host packs bit 62 and bit 63 into bits 30 and 31 of the
descriptor's second dword. Bit 62 leaves the software byte address unchanged.

The swizzled layout uses the first dword in each record, a 64-index group
and a 4-byte element. With record stride `S` and record index `i`, the byte
offset within the allocation is `(i / 64) * 64 * S + (i % 64) * 4` (integer
division). For example, at a 128 B logical stride the first 64 lanes read
contiguous dwords with bit 63 enabled. At zero stride every lane uses index zero.

The descriptor's 14-bit stride field cannot encode 16 KiB or 512 KiB.
Both are represented with 8192-byte records. Consecutive lanes use record
indices spaced by 2 or 64 respectively. This preserves the requested *logical*
stride in linear mode. With address swizzle, at 16 KiB lanes 0–31 read offsets
0, 8, ..., 248 and lane 32 starts at 524288. At 512 KiB each lane selects
the first element of a new group and both layouts yield the same addresses.
All other positive strides use one record per lane. See the address equation
and descriptor in [MI300 ISA §§9.1.5.2 and 9.1.8](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf#page=77).

The host writes a distinct 32-bit value per logical dword to the selected
physical layout. All output lanes are checked against the logical inputs,
including unsigned wraparound during accumulation. Every process emits one
measured dispatch with its full configuration. Fit time against reads per
lane to estimate the cost of an additional round.

## Build and inspect

```sh
make PLATFORM=rocm
BENCH_PARAM_load_mode=buffer BENCH_PARAM_cache_swizzle=on \
  BENCH_PARAM_lane_stride_bytes=128 BENCH_PARAM_num_waves=16 ./strided_read
llvm-objdump -d --mcpu=gfx942 strided_read_buffer.hsaco
```

The global objects take input and output pointers, lane stride and loop count
at argument offsets 0, 8, 16 and 20. The buffer objects take a 16-byte SRD
by value, output pointer, record-index step and loop count at offsets 0, 16,
24 and 28. All four objects export the kernel symbol `strided_access`.

## MI300X page sweep

Use the separate plan in [collect_strided_page.py](../../../scripts/collect_strided_page.py)
for paired TLB experiments. It adds 138 global reads and 126 writes without
multiplying the legacy byte and buffer-mode grids in `params.json`.

From the repository root on a single MI300X with ROCm on PATH:

```sh
make -C tier1/strided_read/hip PLATFORM=rocm
make -C tier1/strided_write/hip PLATFORM=rocm
python3 scripts/collect_strided_page.py --plan
python3 scripts/collect_strided_page.py --gpu 0 --output page-results
```

An exported source tree needs `--source-revision <40-character git SHA>`.
Run the same command to resume. Records include the campaign metadata, clock
readbacks, kernel traces and `samples.csv`. The [AMD clock protocol](../../../docs/amd_wave_clock.md)
also writes `medians.jsonl` and clocked objects. The collector sets
both GFX limits to 1680 MHz, verifies each configuration and collects five
fresh processes per case. The collector skips vector-add warmup by default.
Pass `--vector-add-warmup true` to require a completed warmer before the
target. Timing uses only the target dispatch in both modes. Failed runs
retain a diagnostic directory and do not count toward the five.

Set `BENCH_PARAM_sweep=page` and `BENCH_PARAM_wave_layout=private`. For a
2 MiB-aligned base, a lane accesses `wave * pitch + lane * stride`, with
`pitch = round_up(63 * stride + 4, 128)` in bytes. Each page read wave has
its own region within a workgroup. All workgroups share the input and store
their checksums in disjoint output ranges. Input words contain their local
thread index plus one. The host checks every thread's accumulated value.
The reported page count describes distinct virtual 2 MiB regions accessed
per group and does not imply a hardware page size or placement guarantee.

Both operations use 64 and 512 rounds with a wait after every global dword.
The one-group plan covers temporal strides 192–384 KiB by 8 KiB at four
waves and 384–768 KiB by 16 KiB at two waves. Mapping controls use four waves
at 508, 512, 516 and 520 KiB plus 512 KiB + 128 B. Both temporal and
non-temporal runs test 2/4/8/16 waves at 2048/1024/512/256 KiB respectively
(127 distinct virtual pages each). The extra reads vary
`BENCH_PARAM_num_blocks` over 8, 16, 32, 64, 128 and 304 workgroups
at four waves, 512 KiB and temporal policy.

## MI300X tile sweep

Use `BENCH_PARAM_sweep=tile` to place each wave's 64 global dwords in short
contiguous rows. This separates row width and spacing, which a single stride
cannot vary independently. The paired read/write plan uses one workgroup and
temporal accesses only. Build both hosts as in the page sweep, then run

```sh
python3 scripts/collect_strided_page.py --sweep tile --plan
python3 scripts/collect_strided_page.py --sweep tile --gpu 0 --output tile-results
```

Tile collection also skips vector-add warmup by default and accepts
`--vector-add-warmup true`. The same resume, verification and clock rules apply.
The separate plan has 496 configurations per operation. It leaves the
byte grid in `params.json` and the default page plan unchanged.

| Parameter (prefix with `BENCH_PARAM_`) | Linear sweep |
| --- | --- |
| `reads_per_lane` or `writes_per_lane` | 1, 8, 64, 512 |
| `tile_width` | 2, 4, 8, 16 lanes |
| `row_stride_bytes` | 256, 384, 448, 512, 576, 1024 |
| `num_waves` and `wave_layout` | 1 shared, 4 shared/private, 16 shared/private |
| `lane_order` | linear |

Leave `lane_stride_bytes` at 4. A physical lane `p` in [0,63] normally uses
logical index `j = p`. Its byte offset is
`wave * pitch + (j / tile_width) * row_stride_bytes + 4 * (j % tile_width)`,
using integer division. Shared waves use pitch zero. Private waves round
`(64 / tile_width - 1) * row_stride_bytes + 4 * tile_width` up to 128 bytes.

The 16 extra cases per operation set `lane_order=interleave` at width 8,
448 or 512 byte rows and 1 or 16 shared waves. Each 16-lane group alternates
between two rows using `j = (p / 16) * 16 + (p % 2) * 8 + (p % 16) / 2`.
The address set is unchanged. Compare the slopes of kernel time against
round count to separate per-round costs from address setup and launch time.

Both tile variants compute offsets before the 64-byte-aligned loop. The read
host checks each thread's sum against its input word times the round count
modulo 2^32. The `strided_access` tile arguments at byte offsets 0, 8, 16,
20, 24 and 28 are input pointer, output pointer, row stride, round count,
wave pitch and log2(tile_width). The objects are `strided_read_tile.hsaco`
and `strided_read_tile_interleave.hsaco`.
