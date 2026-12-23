# Sustained vector memory bandwidth on MI300X

One workgroup issues a tile of 32 packed temporal dwordx4 instructions. The
tile's opcode and address sequence are fixed. Setting `burst` to 1, 4, 8, 16
or 32 inserts a wait after each such group; setting it to 0 waits only after
the last tile. `instructions_per_lane` is the total number of dwordx4
instructions per lane (64, 128, 256, 512), **not** the number of tiles.
Address setup, load-result reduction and verification occur outside the
measured instruction loop. Launching a single workgroup keeps all its waves
on one CU.

Each wave owns a private ring. Each instruction uses a 1 KiB slab (64 lanes
× 16 B) and advances the slab by 1 KiB modulo the ring size. `per_group`
divides 32 KiB among the waves; at high wave counts a burst can revisit a
line. `per_wave` provides 32 KiB per wave and therefore 32 different slabs
per tile. The total size is 32–512 KiB depending on wave count. At one wave
the two footprint controls are identical. The measured bytes count
instruction payload, irrespective of cache hits or merged transactions.

The ROCm host verifies every stored word and each lane's final read checksum.
Loads return 128 words per tile. Addressing takes v0, so two adjacent
destination registers (v4–5) are shared between the first and final loads.
Their values are excluded from the checksum. The other 124 returned words
are consumed only after the last wait. This keeps allocation within 128
VGPRs and allows a 16-wave workgroup.

Build with `make PLATFORM=rocm` and run `./sustained_memory`. The standard
GPU Benchmarks entry checks the outputs and emits the target duration from
`rocprofv3 --kernel-trace` (on PATH). For external collection, feed rows such
as `read 0 16 per_wave 512` (operation, burst, waves, footprint, instructions)
to `./sustained_memory --batch` under the same profiler. Batch mode skips the warmer
unless `BENCH_PARAM_vector_add_warmup=true` is set. Fit time against
instructions per lane, with `waves * 64 * 16` logical bytes per increment.
