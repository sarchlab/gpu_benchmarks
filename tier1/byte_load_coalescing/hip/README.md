# Wave64 byte-load coalescing on MI300X

One workgroup issues vector global byte reads on one CU. At a fixed stride,
adding waves increases the number of readers while keeping each wave's work
and input addresses identical. At a fixed wave count, changing the stride
changes which bytes the 64 lanes request together.
The scaling parameter is `lane_stride_bytes`, with a separate series for each
`num_waves` setting.

| Setting | Values | Meaning |
| --- | --- | --- |
| `BENCH_PARAM_num_waves` | 1 (default), 2, 4, 8, 16 | Launch one block with `64 * num_waves` threads |
| `BENCH_PARAM_lane_stride_bytes` | 0, 1 (default), 2, and 4 through 256 in steps of 4 bytes | Lane `l` reads `input[l * lane_stride_bytes]` |
| `BENCH_PARAM_vector_add_warmup` | true (default), false | Run the standard untimed vector-add warmer before the dispatch |

Stride 0 makes every lane read the same byte. Stride 1 makes the wave read
64 consecutive bytes. Stride 256 spreads the 64 lane addresses across 16 KiB.
All waves address the same 128-byte-aligned input. The kernel
is hand-written gfx942 assembly, so even stride 0 executes a vector
`global_load_ubyte` with all 64 lanes active.

## Build and run

On an AMD gfx942 ROCm system:

```sh
make PLATFORM=rocm
BENCH_PARAM_num_waves=8 BENCH_PARAM_lane_stride_bytes=4 ./byte_load_coalescing
```

Each process times one dispatch and emits a kernel record named
`byte_load_coalescing` with GPU event `time_ms`, `host_time_ms`, wave count,
stride, reads per lane, grid dimensions, and verification
status, followed by a summary. Use fresh processes for repeats.

## What the time covers

The host initializes the entire 16 KiB input before timing. Every wave
first loads its own lane addresses and waits. A workgroup barrier ensures
every wave has primed the input on the measured CU before any enters the
loop. The loop starts on a 64-byte boundary so its 28-byte body fits in one
instruction-cache line. Each wave executes it 1024 times:

```asm
global_load_ubyte v3, v1, s[4:5]
s_waitcnt vmcnt(0)
v_add_u32 v2, v2, v3
s_sub_u32 s9, s9, 1
s_cmp_lg_u32 s9, 0
s_cbranch_scc1 .Lread
```

There is at most one outstanding vector load instruction per wave. The
event interval includes the dispatch, address setup, priming load and
barrier, loop instructions and per-thread output store. The 1024 repeats
amortize the one-time work. The scalar kernel-argument reads carry the
base pointers, stride and count. All input data reads are vector byte loads.

For the loop alone, the useful lane-read count is
`num_waves * 64 * 1024`, including repeated requests for the same address.
The number of distinct input bytes is 1 at stride 0 and 64 otherwise. The
number of distinct aligned 128-byte regions addressed per wave is
`min(64, 1 + floor(63 * lane_stride_bytes / 128))`. Actual cache hits and transaction
counts require hardware counters or simulator instrumentation. Reuse of this
small footprint is intended to favor L1 hits. A plateau can reflect scheduling,
load issue, waits, or cache behavior. Qualify clock state and cache residency
separately when interpreting the comparison.
See [measurement interpretation](../../../docs/measurement_interpretation.md).

## Code object and verification

`make PLATFORM=rocm byte_load_coalescing.hsaco` builds just the code object.
The native runner embeds those bytes, loads them through `hipModuleLoadData`,
and launches the symbol `byte_load_coalescing` through `hipModuleLaunchKernel`.
A simulator can load the same file. The kernel accepts four explicit arguments:

| Byte offset | Argument |
| ---: | --- |
| 0 | 64-bit device pointer to the 16 KiB input, aligned to at least 128 bytes |
| 8 | 64-bit device pointer to one 32-bit output per work-item |
| 16 | 32-bit unsigned lane stride in bytes |
| 20 | Positive 32-bit unsigned loop count (1024 in every benchmark configuration) |

The HSA kernarg segment is 280 bytes including the implicit argument area.
Launch a 1D grid with one full workgroup and identical grid and local sizes.
For zero-based input byte index `j`, the runner sets
`input[j] = 1 + ((17*j + floor(j/64)) % 251)`. The CPU checks every work-item
`i` against `(1024 + 1) * input[(i % 64) * lane_stride_bytes]` after timing.
The extra term is the priming load. The host initializes output to
`UINT32_MAX` so a missing store fails verification.

To inspect the prime and the repeated instruction in the linked binary:

```sh
/opt/rocm/lib/llvm/bin/llvm-objdump -d --mcpu=gfx942 \
    --disassemble-symbols=byte_load_coalescing byte_load_coalescing.hsaco
```
