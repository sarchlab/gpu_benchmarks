# Instruction Fetch Layout on MI300X

Does moving a fixed stretch of code across a 4 KiB boundary change how
long a wave spends in the kernel? This benchmark runs the same linear
setup from a small FP32 GEMM at eight byte offsets. The four scalar loads
read kernel arguments. The code stops before the first matrix load.
There are no matrix operations or data stores on the successful path.

## What changes

The x axis is `shift_bytes`. Within the code image, the first of the 517
instructions starts at offset `0x5ec + shift_bytes` in a 4 KiB region.
A taken branch skips the padding. Each variant contains the same 2,496
instruction bytes and the same register check. Each uses a separate entry
in the same code object. The wave-clock prologue occupies space before the
body and leaves those bytes at their original addresses. The entry stub
and both clock probes lie at fixed offsets in the preceding 4 KiB region.
Each wave executes code there on entry and again on exit. Including that
region, shifts 0 and 64 touch two regions and the other shifts touch three.

| Shift (B) | Placement of the setup and the eight-byte move to s19 |
| ---: | --- |
| 0, 64 | The full setup and success check fit in one region. |
| 128, 256 | The end of the setup enters the next region. |
| 508 | The move starts at 0xff8 and ends at the boundary. |
| 512 | The move starts at 0xffc and spans the boundary. |
| 516 | The move starts at byte zero of the next region. |
| 768 | The move starts 252 bytes into the next region. |

Compare 0 and 64 with the larger shifts to look for a cost of fetching
another region. Compare 508, 512 and 516 to test whether splitting one
instruction makes a further difference. The second launch may reuse code
or translations. There is no explicit cache invalidation. A 4 KiB
boundary here identifies a code offset, independent of the page size the
driver uses. Timing alone cannot identify the hardware responsible.

## Collect

Run on gfx942 with ROCm. The ISA check needs LLVM and the packages in
`common_hip/wave_clock/requirements.txt`. From the repository root run

```sh
make -C tier1/instruction_fetch_layout/hip PLATFORM=rocm all check-isa
go build -o gpubench ./cmd/gpubench
./gpubench collect-dispatches --calibration --plan --benchmark instruction_fetch_layout
GPUBENCH_TIMER=wave-clock python3 scripts/collect_rocm.py --gpu 0 \
  --benchmark instruction_fetch_layout --reps 5 --cpu-verify on \
  --vector-add-warmup false --output layout-run
```

The compact and full sweeps each have 16 configurations. Direct runs
use the same values via the `BENCH_PARAM_` prefix. The default shift is
zero. `workgroups` is 1 (default) or 16. The assembly assumes
`waves_per_group=4` with 256 threads in X and `launch_count=2`. Y and Z
are one. Leave `vector_add_warmup` off for calibration. Setting it to
`true` adds one warmup phase before the pair. Scratch initialization can
appear as a single `__amd_rocclr_fillBufferUnAligned` dispatch. The
harness then launches `bench_warmer_kernel` at least once, repeating until
it reaches its 100 ms budget. The count can vary between processes.
The raw trace keeps these dispatches. The reducer checks their sequence
and computes medians only for the two target launches.

Each of the five processes loads one variant and launches it twice on
the same default stream. Each dispatch ends with a synchronized HIP
event. No host print, verification copy, intentional delay or cache flush
separates them. Ordinary runs report the sum of the two HIP event times.
For calibration use the two positional medians in
`layout-run/collection/medians.jsonl`. Each duration is the latest final
wave timestamp minus the earliest first timestamp in that launch, in ns.
This includes launch dispersion. It excludes module loading, the
inter-launch gap, flag inspection and clock-log writeback. Keep the
collector's device objects and hashes for simulator replay.

## Validate

The source and the instrumented kernel both check that the move left
`s19 = 0x20000`. On failure a single lane writes an error into that wave's
slot. Each launch has separate sentinel words. The host maps these flags
before the first launch to avoid a setup copy kernel, waits for both
launches to finish and checks every sentinel with CPU verification on.
The clock log stays in GPU memory. The collector checks the per-wave
timestamps and the reducer requires two matching target dispatches with
the selected geometry, queue, symbol and code image. In ordinary runs,
unchanged flags alone cannot establish launch count.

## Source and replay

`gemm_setup.inc` contains assembly derived from AMD
[hipBLASLt](https://github.com/ROCm/rocm-libraries/tree/develop/projects/hipblaslt)
under the included MIT license. The source was the gfx942 FP32 NN
64 × 64 × 64 kernel with a 16 × 16 output tile, alpha 1 and beta 0 in
the MGPUSim [v5.8.3 replay archive](https://github.com/sarchlab/mgpusim/tree/v5.8.3/gpu_perf_scripts/calibration/release).
The instrumented replay image SHA-256 was
`1795a683c9067708839b565c61813456fb28d2f36eef0ec4cedc1c6a04b96109`.
The common path from image address 0x2f00 up to the first matrix load at
0x472c had 574 dynamic instructions. Unroll it, drop 57 control transfers
and keep the remaining instructions in order. The test checks that the
2,496-byte body has SHA-256
`3915654d75e2de5086a80a07d4b4287777e2504e9f3aaf30812c872cd46662dd`
before and after instrumentation. The checked-in assembly builds without
hipBLASLt or its library binaries.

The first 104 bytes of the argument segment carry the setup words in
`instruction_fetch_layout.hip`, with null matrix pointers used only in
address arithmetic. The next eight bytes carry the error-buffer address.
The first 11 words are preloaded to s2 through s12. The wave-clock
collector appends its trailer at offset 112. The simulator must use the
same selected instrumented image for both positions and advance the
error-buffer pointer by four bytes per wave after the first launch.
