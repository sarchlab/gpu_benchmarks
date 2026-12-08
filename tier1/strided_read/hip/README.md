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
