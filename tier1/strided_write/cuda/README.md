# strided_write (native CUDA)

Repeated 4-byte warp stores whose lanes are a fixed number of bytes apart.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

The HIP version sweeps `writes_per_lane` and waits for every store. NVIDIA GPUs have no instruction to wait for a single store, so stores are issued back to back; the kernel ends when all of them are done.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `lane_stride_bytes` (swept) | Bytes between neighbouring lanes; 0 stores to one dword with all lanes | 0, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 4096, 16384 |
| `writes_per_lane` | Stores per lane at the same address | 1, 8, 64, **512** |
| `num_waves` | Warps in the block (HIP: 64-thread waves) | **1**, 2, 4, 8, 16, 32 |
| `wave_layout` | shared: all warps store to the same addresses; private: every warp has its own lines | **shared**, private |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_lane_stride_bytes=64 BENCH_PARAM_writes_per_lane=512 ./strided_write
```
