# Workgroup handoff across dispatches on gfx942

A producer writes a payload, then a grid-stride consumer sums every dword of
either that payload (`same`) or a separate, equally sized allocation (`other`).
Both dispatches launch 512 workgroups with 64 lanes each, with ordinary temporal
global loads and stores. The timed kernels do not read hardware ID registers.

The optional `BENCH_PARAM_consumer_op` selects `read` (default) or
`read_write`. Both visit the same dwords in the same order and sum the
original values. In `read_write`, each lane also stores `old + 1` modulo
2³² to the exact dword it just read. Each dword has one consumer lane,
so this is a non-atomic read-modify-write without inter-lane sharing.
Both versions wait for the load before using its value. The `vmcnt(0)`
at this point in the RMW loop also drains prior outstanding stores.

The line-handoff group in `params.json` has 13 payload sizes from 512 KiB to 384 MiB. A 512-KiB tile
contains 4096 aligned 128-byte lines. For each tile, every workgroup issues
four wave stores. Each instruction writes one contiguous 32-byte sector in
each of eight different lines, with all lanes active. Let `w` be the workgroup,
`l` the lane, `q` the instruction (0 through 3), and `K` the number of writer
workgroups per line (1, 2, or 4). The dword index within a tile is

```text
owner = (w / K) * K + (w + q) % K
line  = owner * 8 + l / 8
index = line * 32 + q * 8 + l % 8
```

All three modes use one runtime-parameterized instruction stream and cover
the same addresses exactly once. Rotating the quarter ownership changes the
workgroups generating the accesses. Hardware schedules workgroups, so the
number of distinct XCDs per line must be measured separately. The consumer
returns 32,768 unsigned lane sums, 64 per workgroup, with wraparound at 32 bits.

For both buffer modes the host initializes the producer to
`i ^ 0x9e3779b9 ^ 1` and the second allocation to `i ^ 0x9e3779b9`, where
`i` is the global dword index. A store changes every producer dword, and
both candidate consumer buffers then have identical contents. The host fills
the checksum allocation with 0xff before the optional vector-add warmer.
The two dispatches use the suite's synchronized per-kernel timing convention.
After the consumer, the host verifies every producer dword and every lane sum.
In read-write mode it also copies back and checks the full control allocation,
verifying all updated and untouched data in either buffer mode.

```sh
make PLATFORM=rocm all check-isa
BENCH_PARAM_payload_kib=196608 BENCH_PARAM_writers_per_line=4 \
  BENCH_PARAM_consumer_buffer=same BENCH_PARAM_vector_add_warmup=true \
  rocprofv3 --kernel-trace -f csv -d profile -- ./xcd_line_handoff
```

For this legacy profiler check use the start and end timestamps of `xcd_line_producer` and
`xcd_line_consumer` (read) or `xcd_line_consumer_rmw` (read-write) separately
from counter-free traces. The second case for
each K and size uses `BENCH_PARAM_consumer_buffer=other`. A trace records the
gap between the producer and consumer, including host synchronization.

A separate `XCD_HANDOFF_DIAGNOSTIC=1` invocation uses the same producer source
compiled with register reads and one placement record per workgroup. It prints
`placement,workgroup,xcc` and `hw_id,workgroup,raw_hw_id` records. For each
physical line group, invert the owner mapping above for the four quarters and
count distinct XCC IDs. Treat those counts as observed placement of the
diagnostic dispatch. The separate timed code object `xcd_line_handoff.hsaco`
contains all three uninstrumented symbols for hardware and simulation.

## Contiguous block handoff

Set `BENCH_PARAM_pattern=block_handoff` to give one wave64 a contiguous
4 or 8 KiB chunk. The producer writes A. The consumer accesses chunk
`(workgroup + rotation) % num_blocks` on A or, as a control, B. A starts
with dword index i and B with i + 1. Both producer modes leave i + 1 in A.
A write consumer sets i + workgroup + 3. A read/write consumer adds
workgroup + 3 to its input. A read consumer returns each lane's unsigned
32-bit sum. The CPU checks both final arrays and every checksum slot
after the pair. For an unconditional overwrite of A, the intermediate
producer values are only observable in the matched read or B controls.

Lane l touches four dwords starting at byte offset 16*l in each 1 KiB
row. Read/write performs all vector loads before any store, with no
atomics. Both launches follow the same synchronized timing convention
as line handoff. The 22 payload sizes, two producer operations, three
consumer operations, two chunk sizes and six buffer/rotation combinations
give 1,584 cases. The original line sweep still has 156 cases.

The full Tier 1 sweep intentionally includes both patterns. Seven
repetitions add 11,088 processes for block handoff. The dedicated collector
below is an alternative for collecting just those cases and the independent
placement diagnostic. Its dispatches.csv is the input to MGPUSim's block
reference importer. Do not combine repetitions from the two collectors.
Use a new output directory when switching from a prior manifest.

To check both patterns through the generic output parser on a gfx942 host,
run from the repository root after building the executable.

```sh
GPUBENCH_XCD_HANDOFF_BINARY="$PWD/tier1/xcd_line_handoff/hip/xcd_line_handoff" \
  go test ./cmd/gpubench -run '^TestXCDHandoffOutput$' -count=1
```

Run from the repository root after the build above. Use separate directories
for timing and placement. Omit the range to collect every case. Reuse the
same directory to resume with the same executable and device.

```sh
python3 scripts/collect_block_handoff.py --plan
python3 scripts/collect_block_handoff.py --gpu 0 --output timed --start 0 --stop 1
python3 scripts/collect_block_handoff.py --gpu 0 --output observed --diagnostic --start 0 --stop 1
```

Timing uses five fresh processes per case at a 1680 MHz graphics clock
setting. Each compressed record preserves the harness log and the raw
kernel trace. The full sweep writes `dispatches.csv`. The
[AMD clock protocol](../../../docs/amd_wave_clock.md) saves
`dispatches-medians.jsonl` and omits gaps. Use each target's
median duration separately. Diagnostic mode runs once per case and
records the XCD IDs for both workgroups in chunk order. Its placement.csv
reports the fraction of chunks crossing XCDs for A only. B compares
placement without data reuse. Rotation changes logical ownership and
cannot guarantee the placement of a separate timed launch.
