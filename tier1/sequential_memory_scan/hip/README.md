# Sequential memory scan

A single GPU thread reads every dword of buffer A in ascending address order. Its gfx942 assembly loop issues a `global_load_dword`, waits for it with `s_waitcnt vmcnt(0)`, and accumulates a checksum before the next load. Steps are predictable and touch adjacent words; their average timing includes spatial reuse, possible prefetching, loop instructions and dispatch costs. This is a serial scan measurement rather than a random dependent-load latency measurement.

Each process allocates A, initializes two checksum slots, runs the vector-add clock warmer and copies the entire pinned host array of ones into A. The condition selects what happens next.

| Condition | Dispatches in submission order | Measured checksum |
| --- | --- | --- |
| `after_h2d` | Read | One per dword |
| `after_read` | Read, read | One per dword |
| `after_read_write` | Read, write, read | Two per dword |

All read and write dispatches use one workgroup of one thread. The GPU write changes every dword in A to two. The host checks the preliminary read where present and the final read after the whole sequence has finished. Each sum is computed modulo 2³². A preparatory write can have several stores in flight; every read allows one outstanding load.

Build with `make PLATFORM=rocm all check-isa`. For example:

```sh
BENCH_PARAM_array_bytes=1048576 BENCH_PARAM_condition=after_read_write \
BENCH_PARAM_vector_add_warmup=true rocprofv3 --kernel-trace --output-format csv -- ./sequential_memory_scan
```

The last `sequential_scan_read` dispatch is the measured one. Report its trace duration in ns and divide by `array_bytes / 4` for ns per dword. The suite timer also brackets only the final read. Use seven independent processes per configuration. The default warmer executes before H2D so the initializing copy always precedes the chosen GPU access history.
