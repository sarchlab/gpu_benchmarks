# cu_grid (native CUDA)

A fixed amount of integer work per block while the number of blocks grows.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

The programs do arithmetic only, named after the memory kernels they mirror. One lane per warp stores a result. The sweep adds the multiples of the 114 SMs of an H100 PCIe.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `workgroups` (swept) | Blocks of 256 threads | 1, 8, 32, 64, 114, 228, 456, 512, 1024, 2048, 4096, 8192 |
| `program` | empty: no instructions; control_read and control_write: 64 address calculations per thread, with and without a check | empty, **control_read**, control_write |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_workgroups=456 BENCH_PARAM_program=control_write ./cu_grid
```
