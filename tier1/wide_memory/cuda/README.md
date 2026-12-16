# wide_memory (native CUDA)

Warp loads and stores of 1 to 16 dwords per lane, issued as 32-, 64- and 128-bit instructions.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

The HIP version sweeps `rounds`; here the width is swept. The widest single instruction is 4 dwords, as on gfx942. 3 dwords are left out: there is no such load.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `dwords_per_lane` (swept) | Dwords each lane accesses per round: 1, 2 or multiples of a 4-dword instruction | 1, 2, 4, 8, 12, 16 |
| `operation` | Loads or stores | **read**, write |
| `num_waves` | Warps in the block (HIP: 64-thread waves) | **1**, 2, 4, 8, 16, 32 |
| `rounds` | Rounds over the same addresses | 1, 8, 64, **512** |
| `lane_stride_bytes` | Bytes between neighbouring lanes; 0 packs them | **0**, 64, 128 |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_dwords_per_lane=8 BENCH_PARAM_operation=write ./wide_memory
```
