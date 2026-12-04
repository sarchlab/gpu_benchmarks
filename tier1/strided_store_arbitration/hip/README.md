# Strided store arbitration on gfx942

This benchmark measures temporal 32-bit global stores. Each wave owns a separate
128 KiB region. The 64 lanes write to different dwords and each lane waits for
its outstanding store before issuing the next. The final value at every touched
address and the sentinel in every untouched dword are checked on the CPU.

| Experiment (`placement`) | Total waves | `phase_lines` | What changes |
|---|---|---|---|
| `one_group` | 8 or 16 | 0, 1, 2, 4 | Base shifts by this many 128-byte lines between successive waves, modulo 8 lines. |
| `two_groups_one_cu` | 16 | 0, 1, 2 | Two 8-wave groups share a CU. Only group 1 shifts by the specified number of lines. |
| `two_groups_two_cus` | 16 | 0, 1, 2 | Identical stores, with the two groups on different CUs of the same XCD. |

Each row sweeps `lane_stride_bytes` over 128, 256 and 1024. Within each of the
42 resulting series the scaling parameter `writes_per_lane` takes 1, 8, 64 and
512. Fit elapsed kernel time against this count to estimate time per store
round; use the intercept to separate fixed per-dispatch work. A change in slope
with phase measures sensitivity to address layout. Comparing the two placement
arms tests how sharing a CU affects that sensitivity. Neither comparison by
itself identifies a particular physical bank or arbitration policy.

Build and run from the repository root on a gfx942 ROCm device:

```sh
make -C tier1/strided_store_arbitration/hip PLATFORM=rocm all check-isa
go build -o gpubench ./cmd/gpubench
./gpubench run --benchmark strided_store_arbitration --reps 7
```

The full sweep has 168 points, with seven independent processes per point by
default. Set `--reps` to change that number. Each process times one benchmark
dispatch using HIP events on its CU-masked stream. Allocation, data
initialization, CU discovery, the standard vector-add warmer and CPU readback
are outside the event interval. Profilers should filter to the exact symbol
`strided_store_arbitration`; the untimed CU probes use
`store_arbitration_locate_cu`. The event time includes address setup, clock
reads and trace writes within the benchmark dispatch.

The two-group arms probe individual bits of the current HIP CU mask to find
two distinct CUs on the same XCD. Both arms select the first such pair; the
one-CU arm uses its first member. On a restricted device with only one usable
CU, that arm can still run. The single-workgroup probes identify candidate
mask bits. Only the wave records from the measured two-workgroup dispatch
establish where its groups actually ran. A missing candidate pair or a completed
dispatch with mismatched placement fails the sample. Scheduling and achievable
overlap for these masks still require qualification on the target MI300X. Use
the harness's per-process `--timeout` when collecting on a new device.

The kernel record's `params.wave_records` array is indexed by global wave
number (group-major order). Each element contains raw `hw_id`, `xcc_id`,
`begin_tick` and `end_tick`. The clock values are decimal strings to preserve
all bits of the 64-bit GPU `s_memrealtime` counter. They bracket the store loop;
writing the trace itself happens after the second read. Physical CU identity
uses XCC ID and the SE, SH and CU fields of HW_ID. The clock and ID instructions
execute once per wave.

`params.all_wave_overlap_fraction` is the duration shared by **all** wave
intervals divided by the duration of the shortest interval. It is zero if any
wave's interval ended before another began. Interpret short-run timing with
the reported overlap; small loop counts can finish while other waves are still
starting. Every correctly placed sample retains its timing and raw records. For both
placement arms, check the 512-store points' `all_wave_overlap_at_least_70pct`
flags before attributing a slope difference to sustained contention. The 70%
threshold is an analysis convention. An overlapping interval shows the waves were in their timed
loops concurrently; it does not establish that they issued stores on the
same cycle.
