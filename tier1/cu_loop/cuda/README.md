# cu_loop (native CUDA)

Loops of integer arithmetic on one block, with serial or independent operations.

It asks the same question as the [HIP version](../hip/README.md), which is hand-written gfx942 assembly, but the
kernels are written for NVIDIA GPUs, where a warp has 32 threads.

`index` operations are `a * 1 + 4`, `address` operations are `((a << 2) + 4) ^ id`; the constants are kernel arguments, so the compiler cannot merge neighbouring operations. `loop_only` keeps one multiply-add, without which the compiler would remove the loop. The machine code is chosen by the compiler: check it with `cuobjdump -sass`.

| Parameter | Meaning | Values (default in bold) |
|---|---|---|
| `rounds` (swept) | Loop iterations | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 |
| `program` | Loop body | loop_only, compare_branch, index_serial_k1, index_serial_k4, index_independent_k4, index_serial_k16, index_independent_k16, **address_serial_k4**, address_independent_k4, address_serial_k16, address_independent_k16 |
| `waves_per_group` | Warps in the block | **1**, 4, 16, 32 |

Every process launches the timed kernel once and checks its complete result on the host.

```sh
make CUDA_ARCH=sm_90      # H100; plain `make` builds for the local GPU
BENCH_PARAM_rounds=4096 BENCH_PARAM_program=address_independent_k16 ./cu_loop
```
