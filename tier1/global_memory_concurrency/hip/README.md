# Global memory concurrency (gfx942)

Measures how dispatch duration changes with the amount of contiguous data and
the number of workgroups offered. Every block has 256 threads. Each full wave
accesses 64 consecutive dwords (256 B) with ordinary temporal vector memory
instructions. Each payload line belongs to one workgroup and is accessed once.
The kernel issues bundles of up to five independent operations. Reads drain at
the end of each bundle to validate every value; writes drain before completion.

## Parameters

- `payload_bytes` scales from 64 KiB to 16 MiB, with extra points at 1,500,160 B
  and 3,000,320 B (75,008 and 150,016 aligned CFD cells × five dwords). It
  continues from 24 to 128 MiB in 8 MiB increments (25 sizes in total).
- `grid=fixed8|fixed64|fixed256` launches the named number of workgroups and
  advances each thread by the grid width. At small sizes some launched groups
  only emit their completion word. JSON records both launched and payload-active
  workgroups; neither count is a measured occupancy.
- `grid=cfd5` launches a grid covering one field plane. Consecutive accesses
  by one lane are a plane pitch apart. The pitch is the smallest multiple of
  64 dwords that fits a fifth of the payload; the last plane ends at the exact
  payload boundary. Both CFD points have five equally sized planes.
- `operation=read|write|control_read|control_write`. Each control preserves
  its partner's address arithmetic, loop and branch structure. The read control
  supplies the expected value in a register so the identical checks still run.
  Removing or replacing payload instructions also changes the instruction
  footprint; the time difference includes that effect.
- `vector_add_warmup` enables the suite's standard untimed warmer (default false).
  Use false when comparing with a simulator that reproduces the input copies
  and omits the warmer.

All paths emit one 4 B status per launched wave in a separate aligned buffer,
using a private 128 B line per workgroup. The timed read checks every lane of
every load against the indexed input value and records any error in that wave's
status. The host verifies the full payload, completion words, and untouched
padding after timing. The JSON reports useful payload bytes issued and bytes
written to the status buffer; these are logical byte counts. A writeback or
bus-transaction count must be measured separately.

## Build and run

```sh
make -C tier1/global_memory_concurrency/hip PLATFORM=rocm
BENCH_PARAM_grid=cfd5 BENCH_PARAM_operation=write BENCH_PARAM_payload_bytes=1500160 \
  BENCH_PARAM_vector_add_warmup=false \
  ./tier1/global_memory_concurrency/hip/global_memory_concurrency
```

Each process emits one verified kernel timing record. The suite runner controls
repetition (`gpubench run --benchmark global_memory_concurrency --reps 7`).
The four ELF code objects expose separate `global_memory_<operation>` kernel
symbols for filtering traces, collecting counters, and executing the same ISA
in a simulator. Compare uninstrumented or kernel-trace durations with the
matching control configuration. Collect performance counters in separate runs.
A dispatch duration includes work before and during the data operations as
well as completion; it does not by itself isolate the time for an L2 writeback.
