# tensor_throughput — tensor-core MMA instructions (native CUDA)

Runs one tensor-core instruction many times on one SM to measure its throughput and latency. CUDA
only: the instructions are written as inline PTX (syntax as in NVIDIA CUTLASS) and have no HIP form.

| `op` | PTX instruction | Issued by | Needs |
|---|---|---|---|
| `hmma_bf16` | `mma.sync` m16n8k16, bf16 | one warp | sm_80 |
| `hmma_fp16` | `mma.sync` m16n8k16, f16 | one warp | sm_80 |
| `hmma_tf32` | `mma.sync` m16n8k8, tf32 | one warp | sm_80 |
| `dmma_f64` | `mma.sync` m16n8k16, f64 | one warp | sm_90 |
| `hgmma_bf16` | `wgmma.mma_async` m64n64k16, bf16 | four warps | sm_90 |
| `hgmma_tf32` | `wgmma.mma_async` m64n64k8, tf32 | four warps | sm_90 |

| `mode` | Instruction sequence |
|---|---|
| `throughput` | Rotates over independent accumulators (8 for `mma.sync`, 2 for `wgmma`). `wgmma` commits and waits once per 16 instructions, so a small part of the latency is included. |
| `latency` | Every instruction depends on the one before. `wgmma` commits and waits after each, so the cost of that sequence is included. |

## Reading the result

Use the slope of the time over `ops_per_thread`: launch, loop setup, the shared-memory fill of the
`wgmma` kernels and the final store are fixed costs. With 256 threads each SM sub-partition holds two
warps, with 128 threads one.

- `throughput`, `mma.sync`: cycles per instruction and sub-partition = slope in cycles / (threads / 128).
- `throughput`, `wgmma`: cycles per warpgroup instruction and SM = slope in cycles / (threads / 128).
- `latency` with 128 threads: cycles between two dependent instructions = slope in cycles.

Inputs are constants chosen so that each instruction adds exactly 1 to every accumulator element; the
host checks the exact sum of every thread.

## Build and run

```sh
make                      # -arch=native
make CUDA_ARCH=sm_90      # H100 (compiled as sm_90a, which wgmma needs)
BENCH_PARAM_op=hgmma_bf16 BENCH_PARAM_mode=latency BENCH_PARAM_threads_per_block=128 ./tensor_throughput 4096
```

`ops_per_thread` must be a multiple of 16 and `threads_per_block` a multiple of 128.
`params_selected.json` keeps `hmma_bf16` in `throughput` mode; the full sweep is for calibration.
