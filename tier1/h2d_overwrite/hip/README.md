# H2D overwrite on gfx942

Measures how a pinned host-to-device copy changes the next two GPU reads of a
previously GPU-written buffer. Each process executes one configuration. The
target reads reuse the exact `global_memory_read` kernel and layout from
`global_memory_concurrency`.

| Parameter | Values | What changes |
| --- | --- | --- |
| `payload_mib` | 48 through 112, every 8 MiB | Bytes copied and read |
| `initial_state` | `gpu_written`, `swept` | The swept case fills a disjoint 768 MiB allocation after writing A |
| `copy_target` | `same`, `other` | A single equal-sized pinned H2D copy goes to A or to the disjoint buffer B |
| `grid` | `cfd5`, `fixed8` | Natural five-plane geometry or eight workgroups for the measured reads |
| `vector_add_warmup` | `true` (default), `false` | Standard clock warmer before establishing the requested state |

All cases allocate A, B, scratch and status in the same order. Setup uses 256
threads per workgroup and the natural five-plane geometry. In the same-target
arm, setup writes A with the complement of the low bit of the expected indexed
pattern. In the other-target arm it writes the expected pattern directly. Both
arms copy the identical host pattern and produce exactly the same final contents
in A. After the two reads, full verification checks the separate per-wave status
words and their padding for each executed pass. The timed read detects any stale
value. No data copies occur between the reads.

For calibration, order dispatches in the ROCm kernel trace by `Dispatch_Id` on the benchmark queue. Exclude the
clock warmer and setup dispatches (`h2d_prepare`). Record both occurrences of
`global_memory_read` separately as first and second read. Use each dispatch's
end minus start timestamp. The ordinary suite JSON combines the two launches
into a single timing record for the symbol. The sweep and matched-copy controls characterize
observable read timing. They do not identify the physical DMA path.

```sh
make -C tier1/h2d_overwrite/hip PLATFORM=rocm
BENCH_PARAM_payload_mib=80 BENCH_PARAM_initial_state=gpu_written \
BENCH_PARAM_copy_target=same BENCH_PARAM_grid=cfd5 \
rocprofv3 --kernel-trace --output-format csv -- ./tier1/h2d_overwrite/hip/h2d_overwrite
```
