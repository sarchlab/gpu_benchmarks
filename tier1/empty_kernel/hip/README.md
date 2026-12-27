# empty_kernel — Empty-Dispatch Timing Microbenchmark

## Purpose

Measures an empty kernel over a selected grid. Sweeping `num_blocks` and
`block_size` shows how the observed timing interval changes with grid geometry.

The default timed run records two times:

- **`time_ms`** — GPU event interval around one empty dispatch, including grid
  completion and any delay between the recorded events.
- **`host_time_ms`** — host bracket spanning event recording, launch submission,
  error checking, stop-event recording, and synchronization.

Neither is an isolated host launch-call cost. Short GPU intervals can approach
the event timer's resolution; more printed digits or repetitions do not improve
that resolution. See [measurement interpretation](../../../docs/measurement_interpretation.md#empty-dispatch-and-timing-resolution)
for timer qualification and handling zero or near-resolution samples.

## Methodology

This benchmark follows the suite-wide protocol (see the root README
"Measurement Methodology"):

- By default, each execution launches the empty kernel **exactly once** and
  times it with GPU events (`hipEvent`) plus a host chrono bracket.
  See the consecutive-launch mode below for dispatches in the same process.
- When `BENCH_PARAM_vector_add_warmup=true`, a vector-add
  warmer runs ~100 ms of sustained load immediately before the timed launch,
  intended to raise clocks and disturb cache state. Qualify the resulting
  clock state on the target GPU.
- Repetition is a fresh re-execution of the process: `gpubench run --reps N`.

## Files

| File               | Description                                        |
|--------------------|----------------------------------------------------|
| `empty_kernel.hip` | HIP implementation (AMD ROCm + NVIDIA HIP-on-CUDA) |
| `Makefile`         | Build system with platform auto-detection          |
| `params.json`      | Parameter sweep definition for the harness         |
| `relaunch_cases.json` | Paired grid geometries and synchronization modes for the ROCm relaunch collector |

## Building

The Makefile auto-detects the platform (Linux with `/opt/rocm` → ROCm/HIP;
otherwise → CUDA):

```bash
make                  # auto-detect
make PLATFORM=cuda
make PLATFORM=rocm
make clean
```

## Running

```bash
./empty_kernel               # default 1024 blocks x 256 threads
./empty_kernel 4096 128      # num_blocks=4096, block_size=128 (argv override)
```

Parameters are set via `BENCH_PARAM_*` environment variables (which override
argv):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BENCH_PARAM_num_blocks` (or argv[1]) | 1024 | Thread blocks in the empty grid; primary overhead axis. Swept 1 → 2097152 in `params.json`. |
| `BENCH_PARAM_block_size` (or argv[2]) | 256 | Threads per block. Swept at 32 and every multiple of 64 through 1024 in `params.json`. |
| `BENCH_PARAM_vector_add_warmup` | false | Cold-cache clock warmer on/off (suite-wide). |

## Example Output

Progress and device info go to stderr; stdout carries JSON lines — one kernel
record for the single timed launch plus a final summary. Illustrative timings:

```
{"type":"kernel","name":"empty_kernel","iter":0,"time_ms":0.004320,"host_time_ms":0.021500,"params":{"num_blocks":1024,"block_size":256}}
{"type":"summary","total_time_ms":0.004320}
```

- `time_ms` is the GPU event time for the launch; `host_time_ms` is the host
  bracket described above.
- `total_time_ms` is the sum of all emitted records' GPU event times (one
  record here, so they match).

*(Actual values depend on GPU model, driver, and grid geometry.)*

## Notes

- The empty kernel isolates a grid with no body work; event timing still
  includes scheduling effects and timer uncertainty.
- No external dependencies beyond the GPU runtime (CUDA Toolkit / ROCm); the
  directory is self-contained.

## MI300X wave-clock calibration

Does the starting queue affect the first launch, and does the difference
persist across repeated launches? Keep `num_blocks` on the x-axis and group
by `block_size` and `stream_index` alongside the existing controls. Each
geometry appears twice, on **stream 2 and stream 4** in that order. These
one-based indices identify the streams chosen before measurement. They do
not identify XCDs or classify a sample by its observed latency. Prior
small-grid probes suggest a longer first launch on stream 4. Other grid
sizes and later launches can behave differently.

The collectors set `GPU_MAX_HW_QUEUES=8` before starting HIP. Each fresh
process creates eight nonblocking streams, synchronizing each immediately
after creation. No warmup or primer precedes the first launch. Both HIP
events and every dispatch use the selected stream. Stream setup, event
creation, output and teardown are outside the timed bracket. The calibration
value is each dispatch's last wave end minus its first wave start in ns,
reduced by launch position over five processes. No gaps are added.
The empty kernel has no output data. Check the code object and kernel
symbol, grid, queue, order and complete wave-clock records instead.

| MI300X entry point | Base cases | After pairing |
|---|---:|---:|
| Single launch | 187 | 374 |
| Three identical launches, both sync modes | 272 | 544 |
| Three named launches, both modes and both fence scopes | 1,632 | 3,264 |
| Total | 2,091 | 4,182 |

Run from the repository root using a clean gfx942 build and the
[AMD clock prerequisites](../../../docs/amd_wave_clock.md).

```sh
export GPUBENCH_ARCH=gfx942
go build -o gpubench ./cmd/gpubench
./gpubench collect-dispatches --calibration --benchmark empty_kernel --plan
python3 scripts/collect_rocm.py --benchmark empty_kernel --output empty-single
python3 scripts/collect_empty_kernel_relaunch.py --output empty-relaunch
python3 scripts/collect_empty_kernel_relaunch.py --launch-sequences --output empty-sequences
```

Each trace directory keeps `queue_order.csv` with one GPU agent and opaque
queue ID per row in ROCr creation order. The collectors require exactly
eight distinct queues on one GPU. The selected row must match all target
dispatches, including on resume. The raw queue ID can change across
processes. Match runs by the plan's `stream_index`. Use new output
directories for these plans. The protocol rejects Vector Add warmup for
these two variants, since the warmer would introduce another dispatch
before the queue under test.

For a manual probe, set `GPU_MAX_HW_QUEUES=8` and
`BENCH_PARAM_stream_index=2` or `4` before starting the HIP executable.
Omitting the index still selects the ordinary default-stream run.
The MI355X and legacy rocprofv3 sweeps retain their original geometry
and queue policy. Direct AQL remains available as a separate diagnostic
outside the MI300X wave-clock calibration.

## Consecutive launches on MI300X and MI355X

The default invocation and geometry sweep still time one dispatch. To measure
relaunches, set `BENCH_PARAM_launch_count` to 3. The three dispatches use the
same empty kernel and grid in one process. When enabled, the vector-add
warmer runs once before the sequence. `BENCH_PARAM_sync_mode=each` synchronizes after every
dispatch. `BENCH_PARAM_sync_mode=end` enqueues all three on the same stream
and waits once at the end. Its HIP event record covers the whole sequence.

The [AMD clock protocol](../../../docs/amd_wave_clock.md) records launch
durations by ordinal. Clocked samples contain `duration_ns` and the summary
contains `median_ns`. They have no gap or timestamp columns. To study gaps,
use a separate `GPUBENCH_TIMER=rocprofv3` campaign. Its timestamps can
overlap even for ordered dispatches, so retain negative gaps.

From the repository root on the MI300X:

```sh
make -C tier1/empty_kernel/hip PLATFORM=rocm
python3 scripts/collect_empty_kernel_relaunch.py --gpu 0 --output empty-relaunch
```

The dedicated collector uses the 272 base cases in `relaunch_cases.json`. It covers
both synchronization modes, all 17 block sizes and the eight existing grid
sizes through 262,144 workgroups. It runs five independent processes per case. It checks dispatch count,
geometry, queue, ordering and the selected warmer mode. It saves raw
traces, clock readbacks, per-launch samples and medians. The
existing `params.json` keeps the independent geometry sweep unchanged.

Rerun the same command to resume from verified traces. Only the legacy
profiler mode accepts `--reuse-five <prior-output-directory>` for compatible earlier
five-launch captures. It verifies the old clock logs, binary identity, and
all five dispatches before retaining the first three durations. The output
distinguishes these prefixes from native three-launch sequences. For queued
sequences, a prefix can differ from a native sequence because the final
synchronization follows a different launch. Each `lineage.csv` row links
one sample to the complete raw trace and its SHA-256 checksum, and the output
includes the donor campaign clock logs and metadata.

## AQL release-fence sweep on MI300X and MI355X

The optional direct AQL path uses one workgroup of 128 threads and three
launches of an empty gfx942 or gfx950 kernel. Set `BENCH_PARAM_release_fence` to
`none`, `agent`, or `system` to select this path. With the variable unset,
the executable uses the ordinary HIP launch path. The direct path requires
ROCm and a host exposing a single HSA GPU. The collector checks the single
HIP-device prerequisite before changing clocks. Keep `empty_kernel_aql.hsaco`
next to the executable.

Build and collect the six release-fence and synchronization combinations:

```sh
make -C tier1/empty_kernel/hip PLATFORM=rocm
python3 scripts/collect_empty_kernel_fence.py --output empty-aql-fences
```

The collector runs five fresh processes per case. The direct AQL
collector skips vector-add warmup unless passed `--vector-add-warmup true`. The packets use system-scope acquire,
the same barrier bit, and one completion signal per dispatch. Under
`sync_mode=each`, the host waits on each packet's completion signal. Under
`sync_mode=end`, it submits all three packets before waiting on the last
signal. The collector matches the three readbacks in publication order to
the three kernel-trace dispatch IDs. Each readback records the host-published
first word from its application queue before ringing the doorbell. This
checks the submitted header. The profiler can interpose on the queue, so the
readback cannot observe the word consumed by the device.

The archive includes the individual kernel traces, packet
readbacks, clock settings before and after the experiment, and summary
medians in ns. In legacy profiler mode only, a signed gap is calculated from
the next trace start and the previous trace end. Trace windows may overlap, especially
when packets are queued back-to-back.

## Comparing entry points across launches

Set `BENCH_PARAM_launch_sequence` to `AAA`, `ABA`, or `BAA` for three HIP launches.
A and B run the same empty instruction body at separate entry points.
Use either `BENCH_PARAM_sync_mode=each` or `end`. The sequence collector
sets `AMD_OPT_FLUSH=1` for agent scope and `AMD_OPT_FLUSH=0` for system scope
before starting each process, controlling both dispatch fence fields.

From the repository root, the sequence campaign runs all 272 launch geometries
and synchronization combinations in `relaunch_cases.json` for each of the three
orders and both HIP fence scopes. It includes a fresh AAA control in the same
executable and captures all three dispatches by kernel name and ordinal.
The collector verifies the two scope settings in separate runtime-log
diagnostics before timing. Use `--fence-scope agent` or `--fence-scope system`
to collect one scope in its own output directory.

```bash
make -C tier1/empty_kernel/hip PLATFORM=rocm
python3 scripts/collect_empty_kernel_relaunch.py --launch-sequences --output empty-kernel-sequences
```
