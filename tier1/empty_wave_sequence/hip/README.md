# Single-wave empty launch sequence on MI300X

Use this benchmark to ask whether a periodic delay follows the launch
ordinal when there is no application memory access or arithmetic. A process
runs **one sequence** of 16,384 launches by default. Every launch uses the
same `empty_wave` entry on the default HIP stream with exactly one workgroup
of 64 threads. On gfx942 this is one full wave. The wave executes only
`s_endpgm`. The existing [empty kernel](../../empty_kernel/hip/README.md)
benchmark covers short sequences and grid geometry separately.

## Build and check the binary

Run from the repository root on a ROCm host.

```sh
make -C tier1/empty_wave_sequence/hip PLATFORM=rocm all check-isa
```

The ISA check extracts the gfx942 code object from the executable and verifies
that the first instruction at the kernel symbol is `s_endpgm` (BF810000).
Alignment padding after the terminator is unreachable. The kernel has no
output buffer. Check its presence and launch count in the kernel trace.

## Select a timing mode

| Setting | Default | Meaning |
|---|---|---|
| `BENCH_PARAM_launch_count` | `16384` | Decimal launch count from 1 through 1,048,576. The upper bound limits the timing buffer to 16 MiB. |
| `BENCH_PARAM_sync_mode` | `each` | `each` waits after every launch. `end` waits once after all launches. |
| `BENCH_PARAM_vector_add_warmup` | `true` | Run the standard vector-add warmer once before the sequence. Use `false` to disable it for a diagnostic. |

In `each` mode each interval records a start event, submits one kernel,
records a stop event and waits for the stop. The event pair is reused.
In `end` mode one pair brackets the entire sequence. Both modes check
launch errors and report the host bracket through the stop-event wait.

Standard output has one `empty_wave` JSON record and a summary. In `each`
the reported times are sums of the respective event and host intervals.
In `end` they cover the whole batch. These intervals include contributions
from submission or synchronization and can differ from device dispatch
times. See [measurement interpretation](../../../docs/measurement_interpretation.md).

Optionally pass `--timings-csv PATH` with a new file name. The program
writes it **after** the sequence, with columns `first_launch,last_launch,event_ms,host_ms`.
Launch ranges are inclusive and start at 1. Each row covers one measured
interval, so `end` produces only one row. Keep the full interval intact.

## Collect paired traces and unprofiled controls

Use a dedicated MI300X and record the device, clock settings, ROCm and profiler
versions and binary hash. For a calibration comparison use the same clock
policy as the reference campaign, verify the readback and restore the original
settings afterward. The following example runs seven fresh processes per
mode and trace setting. It leaves the machine's clock policy unchanged.

```sh
set -eu
binary="$PWD/tier1/empty_wave_sequence/hip/empty_wave_sequence"
out=$(mktemp -d)
echo "$out"
export BENCH_PARAM_launch_count=16384 BENCH_PARAM_vector_add_warmup=true
for rep in 1 2 3 4 5 6 7; do
    for mode in each end; do
        export BENCH_PARAM_sync_mode="$mode"
        dir="$out/$mode-$rep"
        mkdir "$dir"
        "$binary" --timings-csv "$dir/plain.csv" > "$dir/plain.jsonl"
        rocprofv3 --kernel-trace -f csv -d "$dir/trace" -- \
            "$binary" --timings-csv "$dir/profiled.csv" > "$dir/profiled.jsonl"
        python3 scripts/empty_wave_sequence_trace.py "$dir/trace" \
            --sync-mode "$mode" --repetition "$rep" \
            --launch-count "$BENCH_PARAM_launch_count" > "$dir/samples.csv"
    done
done
```

The extractor requires one warmed process per trace directory. It checks
the requested number of dispatches, one GPU and queue, the fixed geometry,
unique dispatch IDs and a completed warmer. Setup is allowed before the
sequence. Another kernel after the sequence starts invalidates the trace.
The sync mode and repetition come from the supplied labels.

Plot `duration_ns` and `gap_ns` separately against `launch` for each process.
Rows follow dispatch ID order. Duration is `end_ns - start_ns`. The first gap
is blank and each later gap is the current start minus the preceding end,
including negative values if profiler timestamps overlap. Compare the
profiled and plain event and host intervals to assess timing perturbations.
Only the profiled process has per-dispatch timestamps. A delay may appear
in the gap or the dispatch, and a short wave can miss the delayed interval
entirely.
