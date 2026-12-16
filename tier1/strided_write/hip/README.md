# Strided stores on MI300X

One workgroup of 1–16 wave64 wavefronts repeatedly stores one 4-byte word per
lane at a fixed byte stride between lanes. Each round issues one store
instruction, updates the scalar loop counter, waits for the store and
increments the value to store next. The kernel is hand-written gfx942 assembly
([`strided_write.S`](strided_write.S)), so the loop is what the source says:

```asm
write:
    global_store_dword v2, v1, s[4:5]    ; v2 = byte offset, v1 = value; "nt" in the NT object
    s_sub_u32      s8, s8, 1
    s_cmp_lg_u32   s8, 0
    s_waitcnt      vmcnt(0)
    v_add_u32      v1, 1, v1
    s_cbranch_scc1 write
```

gfx942 has no separate store counter (its LLVM feature set lacks `vscnt`), so
`vmcnt` counts vector stores and the wait leaves each wave with at most one
store instruction outstanding. The loop starts on a 64-byte boundary and
occupies 28 bytes.

This is the store counterpart of the
[`strided_read`](../../strided_read/hip/README.md) load benchmark in its
global mode: the same wave counts, lane strides, loop counts and cache
policies, and the same loop with a store in place of the load and a value
increment in place of the accumulation. There is no buffer-addressing mode
here.

| Environment parameter (prefix `BENCH_PARAM_`) | Values |
|---|---|
| `writes_per_lane` (scaling) | 1, 8, 64, 512 (default) |
| `num_waves` | 1 (default), 2, 4, 8, 16 |
| `lane_stride_bytes` | 0, 4 (default), multiples of 4 through 256, 1024, 2048, 4096, 16384, 524288 |
| `cache_policy` | T (default), NT |
| `wave_layout` | shared (default), private |
| `vector_add_warmup` | true (default), false |

The full sweep has 5,600 timing points: 2,800 per wave layout. With one wave the
two layouts store to the same addresses, so those 560 pairs are a
repeatability control.

## Addresses

Lane `l` of wave `w` stores to byte offset `w * pitch + l * lane_stride_bytes`
from a 128-byte aligned base. At stride zero all 64 lanes of a wave store to
one dword.

- **shared**: `pitch` is zero. Every wave stores to the same 64 addresses, as
  every wave of `strided_read` loads from the same 64 addresses. Stores of
  different waves then meet in the same 128-byte lines.
- **private**: each wave has its own region. `pitch` is the 64-lane span,
  `63 * lane_stride_bytes + 4`, rounded up to a multiple of 128 bytes. No two
  waves then store to the same 128-byte line, and every wave has the same
  mapping of lanes to lines as wave zero.

Both layouts execute the same instructions; the host passes `pitch` as a kernel
argument. At the same stride and wave count a pair therefore holds the
instructions and each wave's mapping of lanes to lines fixed. What changes with
the layout is which lines the waves store to: private waves store to disjoint
lines, so there are more distinct lines, over a larger address range. At stride
4 with 16 waves, shared waves store to 2 lines and private waves to 32. The
difference within a pair is the observed effect of moving the waves to disjoint
lines. It does not isolate the cost of several waves storing to one line from
that of the larger footprint. All waves belong to one workgroup, so this
benchmark does not exercise stores to one line from different compute units.

The largest allocation, 16 private waves at 524288 bytes, is about 504 MiB, and
the host reads back a copy of the same size to verify it. All offsets fit in 31
bits.

## Values and verification

In round `r`, counted from zero, lane `l` of every wave stores `(l << 16) + r`.
Waves that share an address store the same value there in the same round, so
the final contents do not depend on which wave's store lands last. After the
dispatch every stored dword must hold its lane's value of the last round. At
stride zero the lanes of one store race, and the dword may hold the last-round
value of any lane.

The host fills the whole allocation with `0xffffffff` before the dispatch, a
value no lane stores, and reads all of it back afterwards, at every stride.
Every byte that no lane stores to must still hold the fill, including the bytes
between lanes and between private wave regions. The emitted `verification`
field is `full_cpu_v1`.

## Entry state

The kernel does not prime its own memory. Before the timed dispatch the host
fills the allocation, writing every byte of it at every stride. Then, with
`vector_add_warmup` on, the suite's vector-add warmer runs, as for the other
Tier 1 benchmarks. The `strided_read` host differs in two ways: it runs no
warmer, and where the loaded dwords span more than they do at a 256-byte
stride (in global mode, at every larger stride) it initializes only those
dwords. `--vector-add-warmup false` removes the first difference; the second
remains.

Every process emits one measured dispatch with its full configuration and the
`wave_pitch_bytes` it passed. Fit time against `writes_per_lane` to estimate the
cost of an additional round, and compare it with the `strided_read` slope at
the same stride and wave count.

## Build and inspect

```sh
make PLATFORM=rocm all check-isa
BENCH_PARAM_lane_stride_bytes=8 BENCH_PARAM_num_waves=16 \
  BENCH_PARAM_wave_layout=private ./strided_write
llvm-objdump -d strided_write_nt.hsaco
```

`make` assembles `strided_write.hsaco` (T) and `strided_write_nt.hsaco` (NT)
and links both into the host program, which loads one with `hipModuleLoadData`.
`check-isa` disassembles the two objects and checks the loop above, and checks
that the host program's own device code (the entry warmer) is built for gfx942;
see the [test notes](../../../tests/README.md#gfx942-strided-stores). `make
PLATFORM=cuda` builds nothing.

Both objects export the kernel symbol `strided_store`. Its arguments are the
base pointer, the lane stride, the wave pitch and the loop count, at offsets 0,
8, 12 and 16. The launch is one workgroup of `64 * num_waves` threads.

## Hardware qualification

The cross-build establishes the instructions, and the host checks cover the
addresses and the verification rule. The benchmark has not yet run on an
MI300X: its execution, verification and timings on gfx942 hardware are pending.

## MI300X page sweep

The [paired page plan](../../strided_read/hip/README.md#mi300x-page-sweep)
adds 126 store configurations with `BENCH_PARAM_sweep=page`,
`BENCH_PARAM_wave_layout=private`, and a 2 MiB-aligned output. It uses the
same T and NT store code objects and the full allocation verification above.
Only the read side of the plan varies workgroup count.

## MI300X tile sweep

The [paired tile plan](../../strided_read/hip/README.md#mi300x-tile-sweep)
adds 480 temporal store configurations and 16 same-address permutation
controls with `BENCH_PARAM_sweep=tile`. The store payload still encodes
the physical lane and zero-based round. Shared waves store identical
values at each address. Verification checks every word, including gaps
that must retain the original fill value.

Both `strided_write_tile.hsaco` and `strided_write_tile_interleave.hsaco`
export `strided_store`. Tile arguments at byte offsets 0, 8, 12, 16 and
20 are base pointer, row stride, wave pitch, round count and log2(tile_width).
