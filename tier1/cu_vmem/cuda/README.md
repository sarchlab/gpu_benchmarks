# cu_vmem (native CUDA)

Blocks of one warp issue groups of K global accesses in their own 512 KiB region and wait for the loaded data after each group.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

The HIP version sweeps `rounds` and encodes K and the number of blocks in `shape`. Here they are separate parameters and the number of blocks is swept.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `workgroups` (swept) | Blocks of one warp | 1, 2, 4, 8, 16, 32, 64, 114, 228 |
| `operation` | Accesses, or the same arithmetic without them (control) | **read**, write, control_read, control_write |
| `ops_per_group` | Accesses per group (K) | 1, **4**, 16 |
| `pattern` | rotate: 128 bytes between accesses, 8 KiB between groups; reuse: always the same dword | **rotate**, reuse |
| `rounds` | Groups | 8, 16, 32, **64** |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_workgroups=16 BENCH_PARAM_operation=control_write ./cu_vmem
```
