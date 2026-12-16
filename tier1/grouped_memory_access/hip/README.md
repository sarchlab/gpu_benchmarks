# Grouped vector memory instructions on gfx942

One workgroup consists of a single fully active 64-lane wave. It issues **K**
consecutive temporal `global_load_dword` or `global_store_dword` instructions
and then executes `s_waitcnt vmcnt(0)`. The scaling parameter **N** counts these
groups. K=64 and N=64 yields 4,096 vector memory instructions and 64 group
waits. Each instruction accesses one dword at the same address from all lanes.

| Parameter | Values |
| --- | --- |
| Operation | Load, store |
| Instructions per group (K) | Every integer from 1 to 16, then 32 and 64 |
| Groups per dispatch (N) | 64, 128, 256, 512 |
| Instruction stride | 0, 4, 8, 16, 128 bytes |
| Group start stride | 0, 8192 bytes |

For zero-based group `g` and instruction `j`, the byte offset from the base
of the 512 KiB allocation is

```text
(g * group_stride_bytes + j * instruction_stride_bytes) % 524288
```

A zero group stride repeats the same starting address. An 8192-byte group
stride visits 64 group starts before repeating. A zero instruction stride
reuses one dword for the whole group. At K=1 the instruction stride has no
effect, providing a cross-check on measurement spread. At K=64 a 128-byte
instruction stride touches 64 distinct 128-byte lines. Every group fits within
its 8192-byte region, including the last region of the ring.

The kernels precompute uniform instruction offsets once. Each group adds the
group offset to the base pointer, issues K adjacent VMEM instructions and waits
once. Load destinations use distinct VGPRs. Stores write the value `g+1` from
every lane. All 36 group loops start on 64-byte boundaries. The disassembly test checks
the alignment, address operands, ring update, countdown, back edge and wait
placement.

## Collection

Build from the repository root on a gfx942 ROCm system:

```sh
make -C tier1/grouped_memory_access/hip PLATFORM=rocm all check-isa
go build -o gpubench ./cmd/gpubench
./gpubench run --platform rocm --benchmark grouped_memory_access --vector-add-warmup=false --db results.db
python3 scripts/analyze_grouped_memory_access.py results.db --session 1 --out-dir group-results --plot
```

Select the session ID from the collection. The sweep has 1,440 configurations
and seven independent executions by default (10,080 dispatches). Set `--reps`
to change the repetition count. Each process initializes the allocation, then
times one dispatch on the default HIP stream. There is no cache primer, and
the vector-add clock warmer is disabled by default. HIP events measure kernel
time. Collect hardware counters in separate passes to establish observed cache
hit rates. Allocation size and address reuse alone cannot identify the cache
that served an access.

Loads export the final group's K results per lane after the loop. The CPU
therefore verifies the contents of that group only. The readback alone cannot
tell how many groups executed. The disassembly test verifies that the loop
initializes its count from N, decrements it once per group and repeats until
zero. Stores update their test value once per group. The CPU compares every
store-buffer dword, including untouched padding, with the final expected
contents. Repeated stores to one address can be observed only through the last
group to write it. H2D setup and CPU verification are outside the timed
dispatch.

## Analysis

For each operation, group stride, instruction stride and K, the script takes
the median kernel time at each N and fits `time_ns = intercept_ns + N *
ns_per_group`. The slope includes issuing K instructions, waiting for them and
controlling the loop. Setup and the load export epilogue have fixed instruction
counts at a fixed K. The slope estimates average additional group cost over
the measured range, N=64–512. With an 8192-byte group stride the first 64
groups complete one lap of the address sequence. Their cost may differ from
later laps that revisit those addresses. A one-time first-lap cost shared by
all four lengths contributes to the intercept.

`timings.csv` records the minimum, median and maximum across repetitions.
`fits.csv` contains 360 fits, with the intercept, the four-point slope and
separate slopes for 64–128, 128–256 and 256–512 groups. Compare interval
slopes and repetition spread to assess linearity. With `--plot`, the script
writes one SVG for each operation and group start stride (four in total).
Each plots ns/group against K with a curve for each instruction stride. Omit
`--plot` for standard-library-only CSV output.
