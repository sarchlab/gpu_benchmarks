# grouped_memory_access (native CUDA)

One warp issues groups of K loads or stores and waits for the loaded data after each group.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

The HIP version sweeps `num_groups`; here K is swept. All lanes of an instruction access the same dword.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `ops_per_group` (swept) | Instructions per group (K) | 1, 2, 3, 4, 6, 8, 12, 16, 24, 32 |
| `operation` | Loads or stores | **load**, store |
| `num_groups` | Groups | 64, 128, **256**, 512 |
| `instruction_stride_bytes` | Bytes between the instructions of a group | 0, 4, 8, 16, **128** |
| `group_stride_bytes` | Bytes between the starts of two groups, within a 512 KiB ring | 0, **8192** |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_ops_per_group=8 BENCH_PARAM_operation=store ./grouped_memory_access
```
