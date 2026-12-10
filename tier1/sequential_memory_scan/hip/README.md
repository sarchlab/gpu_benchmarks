# Sequential memory scan

A single GPU thread reads the first dword of each 128-byte line of buffer A in ascending address order. Its gfx942 assembly loop issues a `global_load_dword`, waits for it with `s_waitcnt vmcnt(0)`, and accumulates a checksum before the next load. Each step advances the 64-bit address by 128 bytes. The timing includes possible prefetching, loop instructions and dispatch costs.

Each process allocates A, initializes two checksum slots, runs the vector-add clock warmer and copies the entire pinned host array of ones into A. The condition selects what happens next.

| Condition | Dispatches in submission order | Measured checksum |
| --- | --- | --- |
| `after_h2d` | Read | One per line |
| `after_read` | Read, read | One per line |
| `after_read_write` | Read, write, read | Two per line |

All read and write dispatches use one workgroup of one thread. The GPU write changes the first dword of each line in A to two. Every other word retains the initial value. The host checks the preliminary read where present and the final read after the whole sequence has finished. Each sum is computed modulo 2³². A preparatory write can have several stores in flight; every read allows one outstanding load.

Build with `make PLATFORM=rocm all check-isa`. For example:

```sh
BENCH_PARAM_array_bytes=1048576 BENCH_PARAM_condition=after_read_write \
BENCH_PARAM_vector_add_warmup=true rocprofv3 --kernel-trace --output-format csv -- ./sequential_memory_scan
```

The last `sequential_scan_read` dispatch is the measured one. Report its trace duration in ns and divide by `array_bytes / 128` for ns per dword accessed. The GPU event timer also isolates the final read. The auxiliary host timer can include waiting for setup. Use seven independent processes per configuration. The default warmer executes before H2D so the initializing copy always precedes the chosen GPU access history.
