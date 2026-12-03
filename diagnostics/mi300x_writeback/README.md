# MI300X writeback interference probe

Does rereading a recently evicted dirty line A delay a previously warmed, unrelated line B? This gfx942 diagnostic times B on a second wave, so waiting for A on the producer's wave cannot by itself stall the observer. The experiment has two phases interleaved on the same device allocation. Run it explicitly when investigating L2 behavior.

    hipcc -O2 -std=c++17 --offload-arch=gfx942 probe.hip -o /tmp/writeback-probe
    /tmp/writeback-probe 24 > samples.csv
    python3 summarize.py samples.csv eviction > eviction.csv
    python3 summarize.py samples.csv interference > interference.csv

Use one repetition for a smoke run. Each repetition launches 792 eviction controls and 3,960 interference trials in shuffled order using one 64 MiB device allocation. Use a quiet MI300X and repeat on fresh allocations to check placement sensitivity. No profiler is needed.

## Eviction controls

Each trial restores A on the same addresses, writes back dirty L2 data with `buffer_wbl2 sc1`, primes candidate sets and warms B, a control line, and A. Dirty trials then write a new value to A. After loading the candidate predecessors, the producer invalidates vector L1 with `buffer_inv sc0`. These maintenance instructions finish outside the timed region. See the [gfx942 memory model](https://llvm.org/docs/AMDGPUUsage.html#memory-model-gfx942).

With one active lane per wave, the producer reads either the hot control (before arm, calibration=1) or the last candidate (after arm, calibration=2). It waits for completion before timing the reread of A. Look for candidate spacing and count where the before arm remains fast and the after arm becomes slow, for the same dirty state and B offset used in the interference experiment. The candidate lines follow a virtual-address stride. Physical mapping and successful eviction must be inferred from these controls. Zero competitors always selects the hot control.

## Independent observer

In the interference trials (calibration=0), the producer immediately follows the last candidate load with either A or the hot control. A second wave in the same work-group times B against a shared start time in LDS. It sweeps five offsets relative to the producer's target and waits only for its own load. Both waves defer output stores until they finish. Instructions are explicit vector dword accesses. Each trial checks the returned words and timestamps on the host.

The CSV stores raw device realtime-counter ticks, including timestamp overhead. These are not shader cycles. `evict_issue`, `probe_issue` and `b_issue` precede their loads. `producer_done` bounds completion of both producer loads; `b_done` follows the observer wait. Use the raw times to check actual ordering. The summary reports a paired interaction in ticks:

    (B latency for dirty A reread − B latency for dirty control)
      − (B latency for clean A reread − B latency for clean control)

Look for a repeatable positive interaction when the observer starts during the producer window, with the effect disappearing before and after it and in the zero-competitor case. Inspect the four arms and the observer overlap fraction before interpreting a median. Both B offsets are candidate placements, with no assumed L2 channel mapping. The clean/dirty control describes the operation performed; the GPU does not expose the dirty bit or timestamp a writeback acknowledgment. A selective delay supports interference visible to B. Both waves share a CU, including its address-generation and vector L1 request/return paths. Those resources can also delay B. Locating the effect at L2 would need an additional control, such as an observer on another CU of the same XCD. A null result is limited to the sampled placements and timings.
