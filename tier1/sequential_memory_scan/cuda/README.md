# sequential_memory_scan (native CUDA)

One thread reads the first dword of every 128-byte line in order, after a chosen history of accesses.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

The six histories are those of the HIP version: a host copy only, a read, a read and a write (of the same buffer or a disjoint 1 MiB buffer), a read and a host copy (likewise). The default is a second read.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `array_bytes` (swept) | Array size | 16384, 32768, 49152, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216, 33554432 |
| `condition` | What happens before the timed read | after_h2d, **after_read**, after_read_write, after_read_write_b, after_read_h2d_a, after_read_h2d_b |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_array_bytes=524288 BENCH_PARAM_condition=after_read_h2d_b ./sequential_memory_scan
```
