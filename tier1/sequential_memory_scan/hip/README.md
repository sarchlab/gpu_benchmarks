# Sequential memory scan

A single GPU thread reads the first dword of each 128-byte line of buffer A in ascending address order. Its gfx942 assembly loop issues a `global_load_dword`, waits for it with `s_waitcnt vmcnt(0)`, and accumulates a checksum before the next load. Each step advances the 64-bit address by 128 bytes. The timing includes possible prefetching, loop instructions and dispatch costs.

Each process allocates A, initializes two checksum slots, runs the optional vector-add clock warmer and copies the entire pinned host array of ones into A. For the two B controls, it then copies ones to a separate 1 MiB buffer B. The last read of A is timed.

| Condition | Operations after initialization | Measured checksum |
| --- | --- | --- |
| `after_h2d` | Read A | One per line |
| `after_read` | Read A, read A | One per line |
| `after_read_write` | Read A, GPU write A, read A | Two per line |
| `after_read_write_b` | Read A, GPU write B, read A | One per line |
| `after_read_h2d_a` | Read A, host copy to A, read A | Two per line |
| `after_read_h2d_b` | Read A, host copy to B, read A | One per line |

Each scan dispatch uses one workgroup of one thread. A GPU write sets the first dword of each line in the selected buffer to two and leaves other dwords unchanged. A host overwrite uses `hipMemcpy` from pinned memory filled with twos before warming. It replaces every dword of the selected buffer. The runtime can use a copy kernel or a copy engine. The exporter excludes runtime copy kernels from the scan dispatch sequence.

Compare each B control with `after_read` to test how accessing an unrelated buffer affects reuse of A. B stays at 1 MiB as A varies, so the two write targets have equal sizes only when A is 1 MiB. B can also compete for cache capacity.

With verification enabled, the host checks both read checksums where applicable and the contents of B in the B controls after the whole sequence has finished. Each sum is computed modulo 2³². A preparatory write can have several stores in flight; every read allows one outstanding load.

Build with `make PLATFORM=rocm all check-isa`. For example:

```sh
BENCH_PARAM_array_bytes=1048576 BENCH_PARAM_condition=after_read_write \
BENCH_PARAM_vector_add_warmup=false rocprofv3 --kernel-trace --output-format csv -- ./sequential_memory_scan
```

The last `sequential_scan_read` dispatch is the measured one. Report its trace duration in ns and divide by `array_bytes / 128` for ns per dword accessed. The GPU event timer also isolates the final read. The auxiliary host timer can include waiting for setup. For [AMD calibration](../../../docs/amd_wave_clock.md) use the median `duration_ns` across five independent processes per configuration. When enabled, the warmer executes before H2D so the initializing copy always precedes the chosen GPU access history.
