# Memory return interference on MI300X

Can a read whose data is ready make progress while an older read is
waiting for data? Compare matched streams that change which wave and
which vector lane issue the reads. A shared ordering queue can delay an
otherwise independent probe. A single timing curve cannot identify a
physical reorder buffer.

## Experimental design

Each of the 320 cases runs one gfx942 assembly dispatch. Scalar cases
use plain `s_load_dword`. Vector cases use `global_load_dword` with a
single active lane. No cache modifiers, polling, atomics or stores to the
input array occur. The number of probe reads excludes warmup.

| Mode | Geometry | Probe | Cases |
| --- | --- | --- | ---: |
| wave | 2, 4, 8 or 16 waves in one group | Scalar or vector lane 0 on all peer waves | 160 |
| wave | 2 waves in one group | Vector lane 1, 4, 16 or 32 on the peer | 80 |
| burst | 1 wave | Younger vector reads on lane 0 or 1 | 40 |
| group | 2 single-wave groups | Scalar or vector lane 0 on the second group | 40 |

**Wave.** Wave 0 follows 16 data-dependent links before a workgroup
barrier, then walks the primary chain. The first walk uses the primary
chain for `hot` and a disjoint twin for `cold`. Both walks use the same
loop. Each chain steps by five modulo 16 over 128-byte lines and ends
in a unique sentinel. These names refer to priming, with no assumption
that the hardware retains or evicts particular lines.

Each peer reads its own private dword once, reaches the barrier, then
reads that dword 0, 1, 2, 4, 8, 16, 32, 64, 128 or 256 times. After each
load it waits for completion and adds the value to a checksum. The
interferer always uses vector lane 0 in vector cases. Switching the
probe lane changes only its EXEC mask. The scalar access has one
address per wave and no lane parameter to interpret.

**Burst.** Lane 0 primes a chain as above. The selected probe lane reads
the first dword of a different, aligned line. Lane 0 issues the first
link of the primary chain, then the probe lane issues 0, 1, 2, 3, 4, 5,
6, 8, 12 or 14 independent reads to distinct registers. These target
successive dwords starting at the beginning of the probe line. All
requests drain at a single `vmcnt(0)` before checksum reduction. The
total includes issue time, the drain and the fixed reduction. This
observes changes in aggregate completion as the active lane changes.
The wave-wide wait cannot reveal which individual response arrived
first.

**Group.** Each role gets a separate workgroup. The probe primes a third
chain before warming its dword to balance conditioning work. There is no
grid barrier or spin loop. The two workgroups may land on the same CU
or miss each other in time. A separate instrumented run below checks
this directly.

## Collect

Use a dedicated gfx942 device. Follow the [clock setup and restoration
procedure](../../../docs/gfx942_diagnostics.md#reproduce-the-measurements)
and run these commands from the repository root. Use fresh output
directories. Save both clock-limit snapshots.

```sh
make -C tier1/memory_return_interference/hip PLATFORM=rocm check-isa
python3 scripts/gfx942_diagnostics.py manifest --benchmark memory_return_interference > return-plan.json
python3 scripts/gfx942_diagnostics.py collect --benchmark memory_return_interference return-times
python3 scripts/gfx942_diagnostics.py placement return-placement
```

The collector shuffles cases within each of five independent processes
per pass. Every case resets the input and output before the target.
Use `--vector-add-warmup true` on either pass to insert the optional warmer. Code can remain resident within one
process. The host checks all wave checksums, inactive output slots and
the complete input array. Each checksum includes conditioning reads.
The [AMD clock protocol](../../../docs/amd_wave_clock.md) takes the
median of five `duration_ns` samples per argument tuple in
`return-times/results.csv`. It writes
`return-times/memory_return_interference-medians.jsonl`. The measurement includes conditioning,
synchronization and result stores.

For one case without a profiler, run the executable directly.

```sh
BENCH_PARAM_path=vector BENCH_PARAM_mode=wave BENCH_PARAM_num_waves=2 \
    BENCH_PARAM_probe_lane=32 BENCH_PARAM_interferer_state=cold BENCH_PARAM_probe_loads=16 \
    tier1/memory_return_interference/hip/memory_return_interference
```

## Read the curves

- At fixed probe length, compare the cold and hot dispatches. Also
  subtract the corresponding zero-probe time from each series to
  expose incremental work. A long flat region can mean that the other
  wave determines the dispatch duration. A larger incremental cost in
  the cold case can reflect blocking or shared service bandwidth.
- Compare vector lane 0 with the other lanes first across waves and
  then within one wave. A change with the lane at fixed addresses
  suggests lane-sensitive behavior. Similar total durations do not
  establish per-wave ordering.
- The placement pass reruns only the 40 group cases with separate
  `observe_scalar` and `observe_vector` entry points. In
  `return-placement/placement.csv`, retain rows with `stable_cus=True`,
  `distinct_cus=True` and positive `overlap_ticks` for cross-CU analysis.
  Check how many hot and cold samples survive in each placement class.
  Compare the probe interval `wg1_end_tick - wg1_begin_tick` within that
  pass. Report it in device ticks, separate from the calibration
  timings. A longer probe on distinct CUs can reflect shared downstream
  resources. It does not prove a device-wide queue.
- The `s_memrealtime` intervals bracket each measured loop, with a zero-load
  control for entry and exit overhead. Overlap means the intervals
  intersect. Placement checks use XCC_ID bits 3:0 and HW_ID bits 15:8
  (SE, SH, CU) from the [MI300 ISA, section 3.12](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf#page=24).
  The CSV preserves raw IDs sampled at both boundaries. Agreement at the
  endpoints cannot exclude a change in between. No placement observed
  in this pass can be assigned to a different uninstrumented dispatch.
