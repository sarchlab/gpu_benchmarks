# Atomic operations

## MI300X calibration

The ROCm manifest describes 441 configurations. Each gfx942 kernel runs
one atomic attempt per lane per iteration for 8, 64 or 512 iterations.
A 256-thread block has four wave64s. The grid contains 1, 512 or 4,096
blocks. The address selection for local thread `t` in block `b` is
`base + ((b / sharing_degree) * 256 + t) * lane_stride_bytes` in bytes,
with integer division.

| address_pattern | lane_stride_bytes | sharing_degree | Configurations |
| --- | --- | --- | ---: |
| shared | 0 | 1 | 63 |
| private | 4 | 1 | 63 |
| strided | 16, 64, 128 | 1 | 189 |
| grouped | 4 | 2, 8, 64 | 126 |

Grouped runs use 512 or 4,096 blocks. Consecutive blocks in a group share
256 counters, one per local thread ID. The `sweep_groups` and
`exclude_non_scaling` fields in `params.json` restrict the sweep to valid
layouts and these seven operation variants.

| atomic_op | datatype | return_value | Work |
| --- | --- | --- | --- |
| atomicAdd | uint32, fp32 | false, true | Add 1 to a counter initialized to 0 |
| atomicMin | uint32 | false, true | Min with 0, starting at UINT32_MAX |
| atomicCAS | uint32 | true | Read via atomic add of 0, then attempt one compare-and-swap to increment |

The assembly uses one global instruction per wave per attempt (two for
CAS) without compiler aggregation. A returning variant waits for each old
value and sums it modulo 2^32 per thread, or counts CAS successes. The
final result store is timed. A non-returning variant waits only at the end.
Comparing these variants includes that dependency, arithmetic and store.

Counter verification checks every destination and every gap between
strided words. Returned values are checked as a checksum per destination.
Different interleavings can produce different per-thread sums, so this
cannot detect compensating errors with the same checksum. CAS successes
are bounded per thread and compared with the actual counter per address.
FP32 uses round-to-nearest-even. Repeated additions of 1 saturate at 2^24,
so attempts above this threshold count operations, not counter changes.
For Min, only the first update to a given counter changes its value.

From the repository root on MI300X, build and inspect the seven loops,
then collect the sweep with clock limits and seven
independent processes per case.

```sh
make -C tier1/atomic_operations/hip PLATFORM=rocm all check-isa
python3 scripts/collect_rocm.py --gpu 0 --benchmark atomic_operations --cpu-verify on --output atomic-results
```

The MI300X command selects 434 configurations. Add `--full` for all 441
when building a complete reference, including the seven shared-address
stress cases at 4,096 blocks and 512 operations per thread.

Use the median target dispatch duration from the rocprofv3 kernel traces.
Exclude warming, copies and setup. The executable embeds the same
`atomic_operations.hsaco` used by the simulator. Example for one case:

```sh
BENCH_PARAM_ops_per_thread=64 BENCH_PARAM_num_blocks=512 BENCH_PARAM_threads_per_block=256 \
BENCH_PARAM_atomic_op=atomicAdd BENCH_PARAM_datatype=fp32 BENCH_PARAM_return_value=false \
BENCH_PARAM_address_pattern=grouped BENCH_PARAM_lane_stride_bytes=4 BENCH_PARAM_sharing_degree=8 \
tier1/atomic_operations/hip/atomic_operations
```

## Legacy single-counter mode

Omitting all five new controls (`datatype`, `return_value`, `address_pattern`,
`lane_stride_bytes`, `sharing_degree`) retains the original CLI, including
the archived `params_selected.json` settings. The native CUDA port runs the same 441-case sweep via inline PTX.
Building this HIP directory manually with nvcc or with a different ROCm
target such as `make PLATFORM=rocm OFFLOAD_ARCH=gfx90a` supports legacy
mode only and rejects the new controls. Use `make clean` when changing
platforms or architectures.

One timed kernel has all threads contend on one unsigned 32-bit counter,
initially zero. Each thread makes exactly `ops_per_thread` attempts. Repetition
belongs to `gpubench --reps`; there is no retry-until-success loop.

| Mode | Work per attempt | Result verification |
| --- | --- | --- |
| `atomicAdd` | `atomicAdd(counter, 1)` | Exact total attempts modulo 2^32 |
| `atomicCAS` | Atomic read via `atomicAdd(counter, 0)`, then one `atomicCAS(old, old+1)` | Every thread's success count is downloaded; their full sum modulo 2^32 must equal the actual counter |
| `atomicMin` | `atomicMin(counter, tid+i)` with unsigned arithmetic | Counter remains exactly zero |

CAS succeeds according to thread interleaving. The return value identifies a
successful update; each thread accumulates these outcomes in a register and
writes one count to its own array slot inside the measured kernel. Verification
checks every count is in `[0, ops_per_thread]` and the full success total is in
`[ops_per_thread, attempted_operations]`. This additional bookkeeping is part of
the measured CAS workload, including its final per-thread store. It adds no
atomic operation beyond the value-preserving atomic read and the CAS itself.
Unsigned counter wrap is intentional, including when the sweep exceeds 2^32
attempts. The atomic read replaces the former racy ordinary load.

The minimum mode measures an unchanged-value workload. A zero candidate can
compare equal; this does **not** prove which physical compare/write path the GPU
uses. The result is neither successful-update throughput nor a claim of peak
hardware atomic throughput. Likewise, CAS attempt throughput is not CAS success
throughput, and includes the cost of the atomic read and success bookkeeping.

## Build and run

```
make PLATFORM=cuda         # nvcc; use PLATFORM=rocm for hipcc
./atomic_operations        # 1024 attempts/thread, 2048 blocks, 256 threads/block
BENCH_PARAM_atomic_op=atomicCAS ./atomic_operations 4096
```

`BENCH_PARAM_ops_per_thread` overrides the optional positional argument; when set,
the positional value is ignored and is not validated.
`BENCH_PARAM_num_blocks`, `BENCH_PARAM_threads_per_block`, and
`BENCH_PARAM_atomic_op` override their defaults. Unknown modes, malformed/nonpositive
effective integers, more than one positional argument, unsafe thread-index products, and
unsupported device geometry fail before measurement. Integer parsing does not
silently truncate or fall back. AMD hardware qualification is separate.

Uploads and allocations precede the optional entry warmer.
`BENCH_PARAM_vector_add_warmup=true` runs the shared vector-add warmer immediately
before the selected kernel. This targets cold cache at a raised clock; achieving
that state requires hardware qualification. `false` disables the warmer.
All downloads and host verification follow timing. Verification or allocation
failure returns nonzero, even if timing records have already been emitted.

## Records and interpretation

Stdout contains one kernel record and a summary with the same GPU event time.
Host wall-clock time is also retained. Stderr reports the verified actual counter,
number of CAS counts checked, and successful CAS total. JSON params include:

- Requested controls and effective `num_threads`.
- `attempted_operations = num_threads * ops_per_thread`.
- `atomic_read_operations`: the same count for CAS, zero otherwise.
- `total_atomic_operations`: twice the attempt count for CAS, once otherwise.
- `success_count_stores`: one per thread for CAS, zero otherwise.
- `counter_bits=32`, `initial_counter=0`, `workload=fixed_attempts_v1` and
  `verification=full_counter_and_cas_counts_v1`.

Counts describe source-level operations, not an assumed number of GPU
instructions. Derive attempt or total-operation throughput downstream from the
appropriate count and raw time; no derived throughput is emitted. CAS results
can differ between processes while attempted work remains fixed.

`tests/atomic_host.py` checks integer admission, count bounds and modulo behavior.
`tests/atomic_measured_result.py` exercises the legacy single-counter cases,
checks emitted work counts, and corrupts actual device results to prove rejection.
