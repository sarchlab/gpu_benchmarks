# instruction_cost (native CUDA)

A loop of one repeated PTX instruction, chained or on independent accumulators.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

The time of one instruction is the slope of the time over `iterations`, divided by `ops_per_iter`; the slope over `ops_per_iter` excludes the loop itself. The default is the reciprocal, which no other benchmark covers; FMA and integer multiply-add are also in the `*_throughput` benchmarks. Instructions are inline PTX; the final machine code is chosen by the compiler.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `iterations` (swept) | Loop iterations | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 |
| `instruction` | Repeated instruction; cvt_i32_f32 is a pair of conversions | fma_f32, mul_f32, add_f32, fma_f64, add_f64, mad_i32, **rcp_f32**, cvt_i32_f32 |
| `dependency` | chained: every instruction uses the result of the one before; independent: rotates over 8 accumulators | **chained**, independent |
| `ops_per_iter` | Instructions per iteration | 1, 2, 4, **8**, 16, 32 |
| `threads_per_block` | Threads of the block | **32**, 64, 128, 256 |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_iterations=4096 BENCH_PARAM_instruction=cvt_i32_f32 ./instruction_cost
```
