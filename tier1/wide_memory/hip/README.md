# Vector instruction width on MI300X

A single workgroup contains 1–16 full waves. Each lane reads or writes a
contiguous vector of 1, 2, 3, 4, or 8 dwords, waits for completion, and
repeats for 1, 8, 64, or 512 rounds. Eight dwords uses two native dwordx4
instructions, with the high half at byte offset 16. All instructions use
the temporal global address space. The three lane strides are the packed
vector size, 32 B and 128 B; the 32 B case is shared for eight dwords.

The waves deliberately address the same 64 lane locations. Corresponding
stores from different waves carry identical values. Every written component,
every gap, and the allocation guard are verified. Loads accumulate the first
dword across rounds and include the remaining dwords of the last round in a
per-work-item checksum; this initial control matches the original width
measurement. The ISA check compares SHA-256 hashes of their linked `.text`
sections against the archived MI300X binaries.

The timed loop starts 64 bytes after kernel entry for nine variants and
128 bytes after entry for `wide_write_2x4`, which initializes eight store
values. Each timed loop fits in a single aligned 64-byte fetch block,
including its backward branch. The two-x4 store comparison therefore
includes a difference in instruction layout. Its timing alone cannot
isolate the cost of changing instruction width.

Build with `make PLATFORM=rocm` and run `./wide_memory`. The standard entry
point reads the manifest's `BENCH_PARAM_*` settings and reports the target
dispatch duration from a counter-free `rocprofv3 --kernel-trace`. Install
rocprofv3 on PATH. The optional vector-add clock warmer uses separate storage.
Batch mode skips it unless `BENCH_PARAM_vector_add_warmup=true` is set. Each GPU Benchmarks repetition executes one verified
target. For [AMD calibration](../../../docs/amd_wave_clock.md), the
collector selects wave clocks and five repetitions by default.

For a bulk trace, feed rows such as `write 4 8 16 64` (operation, dwords per
lane, waves, byte stride, rounds) to `rocprofv3 --kernel-trace -f csv -- ./wide_memory --batch`. Each verified dispatch emits an
`OK` line with its input ordinal and symbol. Fit GPU time against rounds;
the logical bytes per round are `waves * 64 * 4 * dwords_per_lane`. This
includes each lane's access even when different waves reuse the same line.
