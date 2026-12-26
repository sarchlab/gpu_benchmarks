# Dispatch variants on MI300X

How does the sum of dispatch durations grow as one process issues more short
kernels? Each configuration repeats **one** gfx942 entry point in the same
default stream. Compare the first launch with later launches and the change in
the total between successive sequence lengths. A one-time cost moves the
intercept. A sustained per-launch cost changes the slope.

## Sweep

The scaling parameter `launch_count` takes 1, 16, 256 and 4096. The seven
`variant` values produce 28 configurations. The sweep uses `grid_side=4`
workgroups per axis and `block_side=16` threads per axis, for a 64 × 64 grid
of threads. Direct invocations also accept grid sides 1–16 and block sides
1–32 with at least three threads per axis of the grid.

| Variant | Kernarg area | Work before ending |
| --- | ---: | --- |
| `bare` | 0 B | None |
| `unused_args` | 20 B | Two pointers and a 32-bit side length, unused |
| `same_end` | 280 B | Same explicit arguments, padding and hidden launch fields, unused |
| `cp_end` | 280 B | Request CP preload of the first five dwords into SGPRs |
| `one_read` | 280 B | One scalar load of the side length, then wait |
| `arg_only` | 280 B | Three scalar loads of the packed group sizes, side length and pointer pair, then one wait |
| `stencil2d_kernel` | 280 B | The nine-point SHOC stencil on the interior cells |

Use `same_end` as the control for the preload and read variants. `cp_end`
has `s_endpgm` at both the compatibility entry and the preload entry at
+256 bytes. The request is observable in the kernel descriptor. Its unused
values cannot establish whether the hardware honored the request. Differences
between variants include any overlap with dispatch and instruction fetch.
Three scalar loads can overlap with each other too.

## Build and collect

From the repository root on a ROCm system with MI300X, build the runner and
inspect the linked code object. The executable embeds `dispatch_variants.hsaco`.
Use the [AMD clock protocol](../../../docs/amd_wave_clock.md) for calibration.
Replay the exact clocked image saved for each selected symbol.

```sh
make -C tier1/dispatch_variants/hip PLATFORM=rocm all check-isa
go build -o gpubench ./cmd/gpubench
./gpubench collect-dispatches --calibration --benchmark dispatch_variants --plan
./gpubench collect-dispatches --calibration --benchmark dispatch_variants \
  --cpu-verify on --reps 5 --output dispatch-collection
```

Each repetition is a fresh process. The default run skips vector-add warmup.
Explicitly enabling `--vector-add-warmup true` runs the suite warmer once
before the first launch. For direct invocations, leave `BENCH_PARAM_vector_add_warmup`
unset or use exactly `true` or `false`. Keep the two modes separate. Both buffers are
uploaded before timing. No cache flush or clock state is implied.

For a matched profiler check, use the same binary, arguments and clock settings
for both runs. Give each process a new path for the optional per-launch CSV.

```sh
exe=tier1/dispatch_variants/hip/dispatch_variants
export BENCH_PARAM_variant=one_read BENCH_PARAM_launch_count=256
GPUBENCH_DISPATCH_LAPS=plain.csv "$exe"
GPUBENCH_DISPATCH_LAPS=traced.csv rocprofv3 --kernel-trace -f csv -d traced -- "$exe"
```

The runner records HIP start and stop events and synchronizes the stop event
on **every** launch. The optional CSV gives one-based `launch`, `event_ms`
and `host_ms` for that sequence. Host brackets include event recording and
synchronization. The usual JSONL kernel record sums the HIP event and host
durations separately. Printing and verification happen after the sequence.

For calibration use the wave-clock `Duration_ns` ordered by dispatch ID.
Keep every launch, including the first. Sum the per-position medians
across five repetitions for the primary curve, excluding
gaps. Compare with the distribution of per-process sums. Check for profiler
perturbation separately with the paired event and host intervals above.

## Verification

The linked-code check verifies the exact entry instructions and descriptor
layout. The stencil body is pinned to the ROCm 10.2 gfx942 build of
[SHOC Stencil2D](../../../tier2/shoc_stencil2d/hip/) at `-O3`.
Start with `x[i] = ((11*i + 7) % 31) / 32.0f` and zeros in `y`. Swap the
two pointers after every launch, even for empty kernels. The stencil updates
only the interior, so each physical buffer retains its own boundary.
CPU verification checks **both** buffers. Untouched values require bitwise
equality and updated stencil interiors allow 1e-5 absolute error.
