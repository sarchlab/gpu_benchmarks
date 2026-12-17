# memory_level_bandwidth (native CUDA)

Streams packed 16-byte accesses over a working set that is split evenly across the warps of many blocks.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

The HIP version sweeps `passes`; here the working set is swept, across the 50 MB L2 of an H100. A pass sweeps the working set as often as needed to move at least 128 MiB, so compare bandwidths, not times, between sizes. The AMD device-scope policy is left out. Nothing forces one block per SM.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `working_set_mib` (swept) | Working set in MiB | 1, 2, 4, 8, 16, 24, 32, 40, 48, 64, 96, 128 |
| `operation` | Loads or stores | **read**, write |
| `workgroups` | Blocks of 256 threads; 114 is one per SM of an H100 PCIe | 1, 8, 32, 64, **114** |
| `burst` | Loads issued before using their data | **8**, 32 |
| `passes` | Passes of at least 128 MiB | **1**, 2, 4 |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_working_set_mib=32 BENCH_PARAM_operation=write ./memory_level_bandwidth
```
