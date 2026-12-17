# pointer_chasing_vector (native CUDA)

One warp with 1 to 32 active lanes follows a shuffled cycle of nodes after an untimed primer; all lanes load the same address.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

The default is a full warp, because `pointer_chasing_scalar` already measures one lane. Every size times 131,072 steps, as `pointer_chasing_scalar` does. Chains above 48 MiB are not primed.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `array_bytes` (swept) | Array size | 4096, 8192, 16384, 32768, 65536, 131072, 196608, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216, 25165824, 33554432, 50331648, 67108864 |
| `active_lanes` | Lanes that follow the chain | 1, **32** |
| `cacheline_bytes` | Bytes between nodes | **64** |
| `rng_seed` | Seed of the shuffle | **42** |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_array_bytes=1048576 BENCH_PARAM_active_lanes=32 ./pointer_chasing_vector
```
