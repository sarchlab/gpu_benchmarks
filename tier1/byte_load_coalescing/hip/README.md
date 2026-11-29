# Wave64 strided dword loads on MI300X

One workgroup runs a gfx942 kernel with wave64 lanes. All waves use
the same input addresses. Lane `l` repeatedly reads
`input + l * lane_stride_bytes`. The loop waits for the current
vector load before issuing the next one.

| Setting | Values | Meaning |
| --- | --- | --- |
| `BENCH_PARAM_reads_per_lane` | 1, 8, 64, 512 (default) | Scaling parameter for the number of timed loads per lane |
| `BENCH_PARAM_num_waves` | 1 (default), 2, 4, 8, 16 | One workgroup with `64 * num_waves` threads |
| `BENCH_PARAM_lane_stride_bytes` | 0, 4 (default), multiples of 4 through 256, 1024, 2048, 4096, 16384, 524288 | Stride in bytes |
| `BENCH_PARAM_cache_policy` | T (default), NT | Default load or gfx942 non-temporal modifier |

## Build and run

```sh
make PLATFORM=rocm
BENCH_PARAM_num_waves=8 BENCH_PARAM_lane_stride_bytes=4096 \
  BENCH_PARAM_reads_per_lane=8 BENCH_PARAM_cache_policy=T ./byte_load_coalescing
```

The timed launch starts without a warmer or an in-kernel priming access.
Required input uploads occur before it. Those uploads can affect residency
outside the measured CU, so the protocol does not imply a cache flush.
Every fresh process records one kernel dispatch, the launch parameters,
and the CPU verification result.

Use the four loop counts to estimate a fixed dispatch and first-touch term
and a steady-state cost per iteration. The fixed term can contain
translation, data fetch, and other dispatch work. Address translation
and data caching can both contribute as the stride grows. For a
page-aligned base and 4 KiB pages, strides of 1024, 2048, and 4096 bytes
touch 16, 32, and 64 input pages per wave, respectively. The two larger
strides also touch 64 pages at that page size, with wider address spans.
The effective page size and TLB behavior on hardware require measurement.

## Code objects and verification

Every lane loads one 4-byte word. A stride of 4 bytes makes adjacent lanes
read adjacent words. A stride of zero makes all lanes read the same word.
The host initializes the low byte with a deterministic value and the upper
three bytes with zero. Each lane stores the sum of its repeated reads.

`make PLATFORM=rocm byte_load_coalescing.hsaco` builds the T object.
`byte_load_coalescing_nt.hsaco` encodes the same instruction with the NT
bit. Both objects export `byte_load_coalescing` with the same arguments.

| Byte offset | Argument |
| ---: | --- |
| 0 | 64-bit address of the input, aligned to at least 128 bytes |
| 8 | 64-bit address of one 32-bit output per work-item |
| 16 | 32-bit unsigned lane stride in bytes |
| 20 | 32-bit unsigned loop count |

Inspect the measured loop with `llvm-objdump -d --mcpu=gfx942`. After
`global_load_dword`, the loop updates and tests its scalar counter while
the load is outstanding. It waits with `s_waitcnt vmcnt(0)`, accumulates
the returned value, and branches on the comparison result. The CPU checks
that each output equals
`reads_per_lane * input_at((thread_id % 64) * lane_stride_bytes)`.
