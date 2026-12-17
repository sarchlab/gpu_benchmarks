# global_memory_concurrency (native CUDA)

Every dword of a buffer is read or written once by a chosen number of blocks, one 128-byte line per warp instruction.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

Same sweep as the HIP version up to 64 MiB. The default grid is 256 blocks, so that all 114 SMs of an H100 PCIe have work.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `payload_bytes` (swept) | Bytes read or written | 65536, 131072, 262144, 524288, 1048576, 1500160, 2097152, 3000320, 4194304, 8388608, 16777216, 25165824, 33554432, 50331648, 67108864 |
| `grid` | fixedN: N blocks of 256 threads; cfd5: five field planes, as many blocks as one plane needs | fixed8, fixed64, **fixed256**, cfd5 |
| `operation` | Accesses, or the same arithmetic without them (control) | **read**, write, control_read, control_write |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_payload_bytes=3000320 BENCH_PARAM_grid=cfd5 ./global_memory_concurrency
```
