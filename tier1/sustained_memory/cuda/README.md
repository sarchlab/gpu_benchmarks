# sustained_memory (native CUDA)

One block streams packed 16-byte accesses over a 16 KiB ring and waits for the data after every burst of loads.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

The HIP version sweeps `instructions_per_lane`; here the number of outstanding loads is swept. One instruction covers 512 bytes (32 lanes), half of a gfx942 wave, so a ring has 16 KiB. `burst` has no effect on stores.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `burst` (swept) | Loads issued before waiting for their data | 1, 2, 4, 8, 16, 32 |
| `operation` | Loads or stores | **read**, write |
| `num_waves` | Warps in the block (HIP: 64-thread waves) | **1**, 2, 4, 8, 16, 32 |
| `footprint` | per_wave: a 16 KiB ring per warp; per_group: 16 KiB split among the warps | **per_wave**, per_group |
| `instructions_per_lane` | 16-byte accesses per lane | 64, 128, 256, **512** |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_burst=8 BENCH_PARAM_operation=write ./sustained_memory
```
