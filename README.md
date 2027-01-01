# GPU Benchmarks

A comprehensive GPGPU benchmark suite covering microbenchmarks, application workloads, library kernels, alternative language implementations, and ML workloads.

---

## Purpose

This suite provides a **GPU performance reference** for two primary use cases:

1. **GPU hardware comparison** — Characterize and compare GPU performance across vendors, architectures, and generations using a standardized set of workloads spanning raw hardware capabilities to end-to-end applications.

2. **GPU simulator validation** — Provide reference performance data and NVBit instruction traces that GPU architecture simulators (e.g., [BBSim/bb_triosim](https://github.com/sarchlab/bb_triosim)) can use to validate simulation accuracy against real hardware.

The suite is designed to cover the widest possible diversity of GPU compute and memory access patterns, from low-level microbenchmarks through library calls to full ML inference pipelines. Each benchmark supports parameterized scaling sweeps, and all results are stored in a queryable SQLite database for systematic analysis.

---

## Overview

This suite contains **130 benchmarks across five tiers** of increasing complexity and scope, allowing researchers and engineers to evaluate GPU hardware and software stacks at every level — from raw memory bandwidth to end-to-end ML training throughput.

---

## Measurement Methodology

Direct runs, `gpubench run` and calibration skip the extra vector-add warmer by default. When enabled, the untimed warmer aims to raise clocks from idle and evict benchmark data from the last-level cache. Qualify the achieved clock and cache state on each target. A fixed scratch size and duration do not by themselves prove a reproducible hardware state. See [measurement interpretation](docs/measurement_interpretation.md) for the distinction between the protocol's intent and qualified measurement claims.

The rules split cleanly by implementation language: everything that matters when writing the **C/C++/HIP/CUDA benchmark code** is a *benchmark rule*; everything that matters when writing the **Go runner (`gpubench`)** is a *harness rule*. A benchmark binary is a complete, correct measurement on its own; the harness only decides which binaries to run, with which parameters, how many times, and where the output goes.

### Benchmark rules (C/C++/HIP/CUDA)

**Sourcing and code structure:**

1. **Preserve the upstream algorithm; source-level identity is not required.** A Tier 2 benchmark may be an independent HIP/CUDA reimplementation rather than a copy of the upstream source. It is faithful when it preserves the upstream workload's problem definition, mathematical operations or recurrence, algorithmic stages and data dependencies, boundary and termination rules, and asymptotic work and parameter scaling. Exact source text, host scaffolding, memory layout, tiling, thread/block mapping, and kernel decomposition may differ, and portability or correctness fixes are allowed, provided they do not change those algorithmic semantics. Material implementation differences must be documented. Omitting a defining stage, substituting a different algorithm or numerical problem, changing update or convergence semantics, moving defining GPU work out of the measured workload, or changing how work scales is not faithful; such a variant must be brought into alignment or identified as a different benchmark rather than presented as the upstream workload.

2. **HIP and CUDA share one source.** A portable benchmark uses a single `.hip` file that compiles under both `hipcc` (AMD) and `nvcc` (NVIDIA) via `common_hip/hip_cuda_compat.h`. There are no per-vendor copies that could diverge or acquire vendor-specific overhead. Tier 1 and Tier 2 additionally keep a native CUDA port of each portable benchmark in `<bench>/cuda/` (next to the original `<bench>/hip/`); it is a rename-only translation of the HIP source and is what `gpubench --platform cuda` runs. Benchmarks with gfx942-specific assembly declare `"platforms": ["rocm"]` in their manifests.

3. **Shared infrastructure is header-only.** Portable benchmarks use `common_hip/hip_cuda_compat.h`, `common_hip/bench_timing.h` and `common_hip/bench_warmup.h`. The gfx942 assembly benchmarks `instruction_cost`, `instruction_sequence` and `loop_wait` also share `common_hip/gfx942_loop_kernels.h` and `common_hip/gfx942_loop_host.h`. Their Makefiles assemble and embed code objects. The two legacy patterns of `instruction_sequence` reuse the `loop_wait` host header and assembly source, building the objects in their own directory.

**Measurement:**

4. **One measurement per execution.** A benchmark binary executes its operation **exactly once** and times it — no in-program warmup or iteration loop. The single run is the **full algorithm**: an iterative benchmark still runs its complete algorithm (BFS its whole traversal, k-means its whole `max_iter` refinement, a stencil all its timesteps) — "once" means the algorithm is not *repeated*, not that it is truncated. The untimed pointer-chase primer is an explicit entry-policy exception described below.

5. **Vector-add warmup is a measurement control.** When enabled, the warmer runs immediately before the timed operation. It uses a grid-stride read-modify-write kernel over a 768 MiB scratch buffer, repeated toward a target of **~100 ms of sustained load**.

   - Sustained ALU and memory traffic is intended to raise clocks from idle.
   - Touching the separate scratch buffer is intended to evict the benchmark's working set from the last-level cache without priming its own buffers.

   Verify that the scratch footprint exceeds the relevant cache capacity and qualify clock/cache effects on the target GPU. Benchmarks whose subject requires resident data must document their entry-policy exception. [`pointer_chasing_scalar`](tier1/pointer_chasing_scalar/hip/README.md) and [`pointer_chasing_vector`](tier1/pointer_chasing_vector/hip/README.md) run an untimed pointer-chase primer after any warmer and before the timed chase. The primer remains when the warmer is disabled and must be replayed without counting its time in a simulator; actual cache residency still requires target qualification. The warmer is controlled by one measurement parameter read from the environment:

   | Parameter | Env var | Default | Meaning |
   |-----------|---------|---------|---------|
   | `vector_add_warmup` | `BENCH_PARAM_vector_add_warmup` | `false` | Run the untimed vector-add warmer before measurement. Disabling it does not promise a particular cache or clock state. |

6. **The timed bracket contains only the operation under test.** Host-side setup, `hipMalloc`, initial Host→Device uploads, and result verification all happen outside the timed region. For most benchmarks that means **we only care about kernel time** — the bracket contains kernel launches and nothing else. The only exception is a few Tier 1 benchmarks whose subject *is* the transfer (`memory_bandwidth`, `pcie_bandwidth`): there the bracket times the memory-copy operations, because copy time/bandwidth is what they measure.

   Required device-only resets and device-to-device copies between algorithm stages are part of the algorithm. In kernel benchmarks, implement these operations as explicit GPU kernels, time each launch, and emit matching per-kernel records. Initial problem setup remains outside timing and before the entry warmer. When the selected upstream algorithm is hybrid, retain its required host computation and host/device transfers, and document that these gaps are excluded from summed GPU kernel time.

7. **GPU event timing, raw output.** Time is measured with **GPU events** (`hipEvent`/`cudaEvent`) bracketing exactly the enqueued operation — no host wall-clock timing is needed. Benchmarks never compute GFLOPS, GB/s, or latency — they emit the raw time plus the work-descriptor parameters as JSON lines on stdout, and all derived metrics are computed downstream.

8. **Per-kernel records; their sum is the benchmark's execution time.** Each kernel's time is measured and recorded individually (accumulated across that kernel's launches within the run), one record per kernel. The sum of all per-kernel times is emitted as `summary.total_time_ms` — the benchmark's execution time. Data reuse *between* kernels within the run (kernel B reading kernel A's output) is left intact — it is part of the algorithm being measured; only the state *entering* the run is conditioned by the entry policy.

9. **Deterministic, equivalent runs.** Benchmarks that mutate their inputs re-initialize device state before the timed run, so the measured work is identical on every execution.

10. **Every declared parameter drives execution.** A parameter in `params.json` is read by the benchmark and changes what runs; parameters that would merely be echoed into records are not declared.

### Parameter sweeping rules

Each benchmark declares its parameters in `params.json`; the sweep is structured around one scaling axis plus a small set of configuration knobs:

1. **Exactly one scaling parameter per benchmark.** It is the single axis that controls *how much* work the benchmark does (matrix dimension, array bytes, node count, …). It is chosen so performance is a predictable function of it (linear, polynomial, or exponential) — sweeping it traces the benchmark's performance curve.

2. **Scaling values span the interesting range densely.** Typically 20–30 ordered values (ideally at least 10), from sizes small enough to be cache-resident / under-saturate the device up to sizes that far exceed the last-level cache / fully saturate it — so the sweep crosses the hardware's capacity boundaries rather than sampling one regime. Both aligned (power-of-two) and non-aligned sizes are worth including. No device-specific ceiling is assumed (a size that saturates one GPU may not saturate another); the practical upper bound is the harness timeout per run. The value counts here and in rule 3 are empirical guidance, not hard requirements — a benchmark whose meaningful range is narrower may declare fewer values (`gpubench validate` flags shortfalls as warnings, not errors).

3. **Non-scaling parameters change *how* the work is done, not how much.** Block size, mode, precision, algorithm variant — typically 3–5 values each, with a required default. By default the harness sweeps their cartesian product; `--sweep-non-scaling=false` pins them to defaults.

4. **Every swept value must matter and must work.** Each value changes execution (no placeholder values whose runs would be identical), and every combination respects the benchmark's intrinsic constraints so it runs correctly — a value list that silently produces broken or duplicate runs is a bug in `params.json`.

5. **Measurement controls are not sweep parameters.** `vector_add_warmup` is fixed per run (see harness rules), never crossed into the sweep.

### Harness rules (Go, `gpubench`)

1. **Orchestrate, never alter.** The harness selects parameter configurations, launches benchmark processes with `BENCH_PARAM_*` environment variables, and stores their stdout — it contains no measurement logic and never post-processes a time.

2. **Repetition = process re-execution.** Because each benchmark execution is one complete, independent measurement, `gpubench run --reps N` simply runs the binary N times from scratch (fresh `hipMalloc`, fresh context, fresh clock state) — every sample is fully independent, capturing process- and allocation-level variance. Take the **minimum** GPU time across reps for the least-perturbed sample; use higher rep counts only when characterizing run-to-run variance itself.

3. **Measurement controls are fixed, not swept.** `vector_add_warmup` is a measurement control, not a workload parameter, so it is excluded from the non-scaling cartesian sweep — it is fixed for a whole run to its default unless overridden globally: `gpubench run --vector-add-warmup true|false`. The value used is recorded per run in the database.

4. **Store raw, derive downstream.** Every run's parameters, per-kernel times, and summary land in SQLite exactly as emitted; GFLOPS/GB/s/latency are computed later by analysis scripts, never at collection time.

5. **Traces omit the warmer.** During NVBit trace collection the harness forces `vector_add_warmup=false`. The raw capture retains benchmark-launched kernels, including `pointer_chasing_scalar`'s untimed primer. On ROCm, the same replay rule applies to both `pointer_chasing_scalar` and `pointer_chasing_vector`. Replay the primer to establish cache state and exclude its time from measured latency. See the [cache-latency replay requirements](tier1/pointer_chasing_scalar/hip/README.md).

### Notes for MI300X data collection

**Collect the ROCm Tier 1 and Tier 2 calibration suite.** From a checkout on a Linux
ROCm host with the [build prerequisites](#prerequisites), Go 1.24+, Python 3.10+,
the [wave-clock dependencies](docs/amd_wave_clock.md#running), `amd-smi`,
and access to set and restore the GPU clock, run:

```sh
python3 scripts/collect_rocm.py --output dispatch-collection
```

Use `GPUBENCH_ARCH=gfx942` for MI300X or `GPUBENCH_ARCH=gfx950` for
MI355X. Rebuild from scratch for each target. MI355X hardware validation
is pending. The [compact calibration set](docs/mi300x_selection.md) selects
32,373 of 38,186 Tier 1 and 2 configurations for the default MI300X
wave-clock run. MI300X with rocprofv3 selects 32,186 of 37,999.
MI355X with either timer selects 32,072 of 37,885.
Pass `--full` for all declared configurations. Add `--include-cache-lines`
for the separate cache-line stride sweeps. These counts cover the generic
collector only. Of the 4,182 [MI300X Empty Kernel cases](tier1/empty_kernel/hip/README.md#mi300x-wave-clock-calibration),
374 are in this plan and 3,808 use the dedicated relaunch collector.

The script builds the benchmarks and runs **five independent processes per
configuration**. The [AMD hardware-clock protocol](docs/amd_wave_clock.md)
pairs physical launches by position and takes their median duration. Each
duration spans the earliest wave start to the latest wave end. Save the
clocked code objects with the result for replay. To use the legacy profiler
in a separate campaign, set `GPUBENCH_TIMER=rocprofv3`.
Calibration skips the independent 768 MiB
vector-add warmer so it does not disturb the state left by input setup. No
target workload is replayed for clock warmup. The scalar/vector pointer chases retain
their intentional chain primers. All algorithm stages and the original trace
CSVs, including repeated launches, primers and any scratch warmers, are preserved.
The wide and sustained bandwidth wrappers use the selected timer.
Individual wave timestamps are discarded after reduction.
Full ROCm calibration skips the CPU reference and result comparison by default.
Pass `--cpu-verify on` to run them. Direct benchmark runs still verify by
default. Both modes retain the GPU workload, required host computations, HIP
error checks, and trace validation. The collection records the selected mode
in `collection/collection.json`. Resume with the same mode and benchmark
sources. Use a new output directory when changing timing methods.

On a multi-GPU host, supply `--gpu HIP_INDEX` with device visibility masks
unset. The script resolves that index to its PCI address, exposes only that
GPU to the workloads, saves its initial GFX limits and performance level,
sets both bounds to 1,680 MHz by default, and verifies the readback (all eight
GFX domains on MI300X). Override the requested frequency with `--clock-mhz`.
`clocks.jsonl` records configured bounds and actual frequency samples during
the sweep. The sampled frequency can differ from the requested limits.
Completion, benchmark failure and handled interruptions restore the prior state.
Run on an exclusively available GPU with no competing clock controls.

For a shorter campaign select `--tier` or `--benchmark`, or override
`--reps`. Run the same command with the same output directory after stopping the previous
collector. An empty directory starts a new sweep. An existing campaign skips
successful repetitions with recorded trace files and reruns failed, incomplete,
and missing repetitions. The plan, repetition count, host, GPU, clock setting
and profiler version must match. Across collector revisions, resuming also
requires the original commit to be available locally and the benchmark sources
and CPU verification mode to match.
Use a different output directory to repeat a campaign from scratch. Individual failures are retained in the run log; remaining cases
continue and the command exits nonzero if any repetition failed. Send the whole
**dispatch-collection/** directory, including the clock log and the `collection/`
subdirectory with `collection.json`, `plan.json`, `runs.jsonl`, `dispatch/`,
`medians.jsonl` and the `objects/` directory.

For separate collection across any of the five ROCm tiers, use
`go run ./cmd/gpubench collect-dispatches --output all-tier-dispatches`.
That generic command leaves clocks alone. Tier 3–5 workloads need their own
libraries, models or services.

**Vector-add warmup.** The following entry points skip
the extra scratch kernel by default. To restore the warmed protocol, use
the option for the entry point that starts the measurement.

| Entry point | Enable the warmer |
| --- | --- |
| `gpubench run`, `gpubench collect-dispatches` (with or without `--calibration`), `scripts/collect_rocm.py` | `--vector-add-warmup true` |
| Empty-kernel, strided-page and block-handoff collectors, gfx942 collect/placement, CU issue and loop layout plans | `--vector-add-warmup true` |
| Tier 4 DSL and Tier 5 generation `collect.py` | `--vector-add-warmup true` |
| Direct executions, including `--batch` and `--sweep` | `BENCH_PARAM_vector_add_warmup=true` in the process environment |

**MI300X Empty Kernel exception.** The two fixed streams require a clean
first launch. In a warmed MI300X wave-clock calibration, the generic
collector skips only `empty_kernel` and reports the omission on stderr,
including with `--plan`. Explicitly selecting `--benchmark empty_kernel`
or running the dedicated HIP relaunch collector with warmup enabled
fails. Collect the paired streams separately with warmup off. For a
warmed default-stream diagnostic, use `gpubench run`, a direct invocation
without `BENCH_PARAM_stream_index`, or a separate
`GPUBENCH_TIMER=rocprofv3` campaign.

Direct executions honor an exported `BENCH_PARAM_vector_add_warmup=true`.
Set it to `false` explicitly to disable an inherited warmer. Tier 3 offline
collectors read the selected mode from host logs and check it against the raw trace.

Use a separate output directory for each mode. The dispatch plan records
the choice per configuration. To resume a fully warmed plan, pass
`--vector-add-warmup true`. The usual source revision and compatibility
checks still apply. Older generic collections with mixed per-manifest
warmup settings require a fresh output directory.

Profiler `--resume` and database-guided NVBit trace selection match the
full timing configuration, including the warmup setting. To match older
warmed runs, pass `--vector-add-warmup true`. NVBit capture still forces
the warmer off after selection.

The H100 pipeline (`scripts/run_all.py`) defaults to off for checks, profiling,
trace selection and reporting. Pass `--vector-add-warmup true` to use warmed
timings throughout. The [standalone timing readers](docs/trace_collection.md)
also recognize older warmed-only databases automatically.

Gap CSVs have only a header without warmers, and
DSL and generation report a null warmer gap. CPU verification, required
primers, algorithm stages and synchronization are independent of this flag.
Ordinary `gpubench run` uses the manifest default unless overridden. The
H100 qualification tests for CUDA N-body and ALTIS Particle Filter explicitly
enable the warmer in both verification and the generated qualification
workspaces to preserve their recorded protocol.

**Use returned data in MGPUSim.** From this repository, supply the current
MGPUSim hardware reference as a template for simulator arguments and expected
launches. Repeat `--template` for other reference sources in the release plan.

```sh
python3 scripts/export_dispatch_reference.py dispatch-collection/collection \
  --template ../mgpusim/gpu_perf_scripts/calibration/release/mi300x-v1.2.json.gz \
  --output collaborator-reference.json.gz
```

Use the resulting file with the release calibration workflow script's
`--reference` option. For each launch ordinal the exporter takes the median
of `Duration_ns` in a wave-clock campaign, or of
`End_Timestamp - Start_Timestamp` in a legacy profiler campaign. Keep
the [object archive](docs/amd_wave_clock.md#replay-and-files) with the
clocked reference so the simulator can replay the same binary. The exporter
checks launch names, geometry and order, retains separate same-name launches,
and excludes the first (primer) launch for scalar/vector pointer chasing.
Each exported case records whether the raw trace showed a vector-add warmer
completing before the first target on its GPU. Explicitly contradictory
warmup settings, inconsistent launches and ambiguous submission order reject
that case; templates lacking historical warmup metadata provide no evidence
of the old warmup state. For a template explicitly marked as warmed, collect
with `--vector-add-warmup true`. For the default collection, use a compatible
template without a warmed requirement. The export reports rejected and incomplete cases
while preserving valid cases. All raw measurements remain available.
Coverage follows the hardware manifests: dedicated MGPUSim campaigns such
as the extended cache-line stride and loop-head layout sweeps have additional
points outside those manifests. No template
timings enter the new reference.

Observed on AMD Developer Cloud "AMD Instinct MI300X VF" instances (ROCm 10.2.0) on 2026-11-26:

- **Cap and record the GPU core clock.** The v1.1 reference timings were taken at about 1680 MHz, while these instances run at 2100 MHz by default; compute-bound kernels are 1.25 times faster at 2100 MHz and memory-bound kernels about the same. Before collecting, run `amd-smi set -L sclk max 1680` and check that every `GFX_n` in `amd-smi metric --clock` shows that limit. Afterwards run `amd-smi set -L sclk max 2100` and write `auto` back to `/sys/class/drm/card*/device/power_dpm_force_performance_level`. Keep the cap value and a clock log (`amd-smi metric --clock`, or `freq1_input` under the card's `hwmon` directory) with the data.
- **Without a cap the clock depends on load:** about 130 MHz idle, 2100 MHz with one wavefront, about 1930 MHz with the whole GPU busy at its 750 W power cap, and the kernel that follows the warmer is slower for roughly its first millisecond.
- **Only selected dispatches are measured.** The following describes historical profiler traces. `pointer_chasing_scalar` launches `pointer_chase_kernel` twice, and `pointer_chasing_vector` launches `vector_pointer_chase_kernel` twice. For either benchmark the first dispatch primes the chain and the second is timed. `bench_warmer_kernel` and `__amd_rocclr_fillBufferUnAligned` are never the measurement.
- **Clear stray `BENCH_PARAM_*` variables** from the shell first; a benchmark reads all of them, including parameters the sweep does not set.

---

Benchmark names used in earlier collections map to the current names below. Kernel symbols in profiler output are stable across the rename.

| Earlier name | Current name |
|---|---|
| `strided_access` | `strided_read` |
| `strided_store` | `strided_write` |
| `cache_latency` | `pointer_chasing_scalar` |
| `cache_latency_vector` | `pointer_chasing_vector` |
| `vmem_group` | `grouped_memory_access` |

## 5-Tier Structure

| Tier | Name | Description |
|------|------|-------------|
| **Tier 1** | Microbenchmarks | Low-level hardware characterization: memory bandwidth, compute throughput (FP32/FP64/FP16/INT32), cache latency, code-fetch latency, PCIe transfer rates, atomic ops, warp shuffles |
| **Tier 2** | Application Benchmarks | Classic GPU benchmark suites: SHOC, PolyBench-GPU, Rodinia, Parboil, HeteroMark, CUDA SDK Extended, NPB-GPU, Altis, Lonestar GPU, Graph Analytics, Chai; financial workloads with unresolved upstream attribution |
| **Tier 3** | Library Benchmarks | Vendor and third-party library kernels: cuBLAS, CUTLASS, cuFFT, cuSPARSE, cuDNN |
| **Tier 4** | Alternative Languages | Non-CUDA implementations: Triton, TLX, FlyDSL, BabelStream |
| **Tier 5** | ML Workloads | End-to-end machine learning training/inference and LLM benchmarks: ResNet-50, BERT, GPT-2, ViT, NanoGPT, SDPA, torch.compile, vLLM, llama.cpp, Ollama, LLaMA, TinyStories, SmolLM2, DeepSeek, Qwen, GLM, Phi, Mistral, gpt-oss, BERT fine-tune, Whisper, Stable Diffusion, MoE, RAG, CoT, Multi-Agent, SDXL, GPT-NeoX, DLRM, GNN, GPT-J, RetinaNet, UNet3D |

---

## Directory Layout

```
gpu_benchmarks/
├── Makefile                        # Root build file
├── README.md                       # This file
├── tier1/                          # Microbenchmarks
│   ├── Makefile
│   ├── memory_bandwidth/
│   ├── fp32_throughput/
│   ├── fp64_throughput/
│   ├── fp16_throughput/
│   ├── int32_throughput/
│   ├── tensor_throughput/           # CUDA only: tensor-core MMA instructions
│   ├── pointer_chasing_scalar/
│   ├── pointer_chasing_vector/       # gfx942 dependent VMEM pointer chase
│   ├── instruction_pointer_chase/   # gfx942 dependent branch chain
│   ├── instruction_startup/         # gfx942 empty dispatch with a PC conditioner
│   ├── instruction_page_chase/      # gfx942 fixed-work virtual-region sweep
│   ├── instruction_fetch_layout/    # gfx942 straight-line GEMM code placement
│   ├── instruction_fetch_interference/
│   ├── memory_return_interference/
│   ├── mfma_issue/
│   ├── scalar_atomic_service/
│   ├── scalar_polling/
│   ├── code_fetch_latency/
│   ├── cache_bandwidth/
│   ├── pcie_bandwidth/
│   ├── mixbench/
│   ├── shared_mem_bandwidth/
│   ├── atomic_operations/
│   ├── warp_shuffle/
│   ├── empty_kernel/
│   ├── dispatch_variants/         # gfx942 launch-count sweep with seven entry points
│   ├── instruction_sequence/       # ROCm only: matched gfx942 producer/consumer pairs
│   ├── instruction_cost/           # one repeated instruction (gfx942 assembly, CUDA)
│   ├── strided_read/               # dword reads at controlled lane strides
│   ├── loop_wait/                  # ROCm only: hand-written gfx942 assembly kernels
│   ├── cu_loop/                    # gfx942 loop control and dependencies
│   ├── natural_workgroup_placement/ # unmasked gfx942 leader-wave placement by grid shape
│   ├── cu_grid/                    # fixed-work control and empty grid scaling
│   ├── cu_vmem/                    # grouped VMEM concurrency
│   ├── l2_index_placement/         # fixed-VA fast and slow XOR rings
│   ├── l2_index_probe/             # gfx942 one-lane L2 index probe
│   ├── sequential_memory_scan/     # gfx942 one-lane sequential reads after H2D
│   ├── h2d_overwrite/              # gfx942 first/second read after host overwrite
│   ├── global_memory_concurrency/  # gfx942 full-line reads/writes and matched controls
│   ├── xcd_line_handoff/    # gfx942 workgroups sharing sectors across dispatches
│   ├── strided_write/              # dword stores at controlled lane strides
│   ├── strided_store_arbitration/  # gfx942 store address phase and CU placement
│   ├── wide_memory/                # gfx942 vector width and matched single-workgroup writes
│   ├── sustained_memory/           # gfx942 packed bandwidth versus interval between drains
│   ├── store_ack_latency/          # gfx942 store bursts, wave count and base offset
│   ├── memory_level_bandwidth/     # gfx942 bandwidth across cache capacities versus CUs
│   └── grouped_memory_access/       # One-wave gfx942 read and write group timing
├── tier2/                          # Application benchmarks (61)
│   ├── Makefile                    # builds <bench>/cuda (NVIDIA) or <bench>/hip (ROCm)
│   │                               # each <bench>/ holds hip/ (HIP source) and cuda/ (native CUDA port)
│   ├── shoc_fft/
│   ├── shoc_gemm/
│   ├── shoc_reduction/
│   ├── shoc_scan/
│   ├── shoc_sort/
│   ├── shoc_spmv/
│   ├── shoc_stencil2d/
│   ├── shoc_triad/
│   ├── polybench_2dconv/
│   ├── polybench_2mm/
│   ├── polybench_3dconv/
│   ├── polybench_3mm/
│   ├── polybench_atax/
│   ├── polybench_bicg/
│   ├── polybench_correlation/
│   ├── polybench_fdtd2d/
│   ├── polybench_gemm/
│   ├── polybench_gramschmidt/
│   ├── polybench_jacobi2d/
│   ├── polybench_mvt/
│   ├── polybench_syr2k/
│   ├── rodinia_backprop/
│   ├── rodinia_bfs/
│   ├── rodinia_gaussian/
│   ├── rodinia_hotspot/
│   ├── rodinia_hotspot3d/
│   ├── rodinia_kmeans/
│   ├── rodinia_lavamd/
│   ├── rodinia_lud/
│   ├── rodinia_nw/
│   ├── rodinia_pathfinder/
│   ├── rodinia_srad/
│   ├── parboil_cutcp/
│   ├── parboil_histogram/
│   ├── parboil_lbm/
│   ├── parboil_sgemm/
│   ├── parboil_spmv/
│   ├── parboil_stencil/
│   ├── cuda_transpose/
│   ├── heteromark_aes/
│   ├── heteromark_fir/
│   ├── cuda_nbody/
│   ├── cuda_convolution_separable/
│   ├── cuda_scan_large/
│   ├── tango_blackscholes/
│   ├── tango_binomial_options/
│   ├── npb_cg/
│   ├── npb_ep/
│   ├── npb_is/
│   ├── npb_mg/
│   ├── altis_cfd/
│   ├── altis_gups/
│   ├── altis_particlefilter/
│   ├── altis_raytracing/
│   ├── lonestar_bh/
│   ├── lonestar_sssp/
│   ├── graph_cc/
│   ├── graph_pr/
│   ├── graph_tc/
│   ├── chai_hsto/
│   └── chai_cedd/
├── tier3/                          # Library benchmarks (12)
│   ├── Makefile
│   ├── cublas_sgemm/
│   ├── cublas_dgemm/
│   ├── cublas_hgemm/
│   ├── aiter_rmsnorm/
│   ├── aiter_flash_attention/
│   ├── aiter_paged_attention/
│   ├── aiter_moe_topk/
│   ├── aiter_per_token_quant/
│   ├── aiter_rope/
│   ├── aiter_silu_and_mul/
│   ├── hipblaslt_gemm/
│   ├── miopen/
│   ├── rocblas/
│   ├── rocfft/
│   ├── rocprim/
│   ├── rocsparse/
│   ├── cublas_gemv/
│   ├── cublas_batched_gemm/
│   ├── cudnn_conv/
│   ├── cudnn_batchnorm/
│   ├── cufft_1d/
│   ├── cufft_2d/
│   ├── cusparse_spmv/
│   └── cutlass_gemm/
├── tier4/                          # Alternative language benchmarks (8)
│   ├── Makefile
│   ├── babelstream/
│   ├── dsl/
│   ├── triton_vector_add/
│   ├── triton_gemm/
│   ├── triton_softmax/
│   ├── triton_layer_norm/
│   ├── triton_dropout/
│   └── triton_flash_attention/
├── tier5/                          # ML workloads (34)
│   ├── Makefile
│   ├── resnet50_train/
│   ├── resnet50_infer/
│   ├── bert_inference/
│   ├── bert_finetune/
│   ├── nanogpt_train/
│   ├── gpt2_generate/
│   ├── vit_inference/
│   ├── sdpa_bench/
│   ├── torch_compile_bench/
│   ├── vllm_offline/
│   ├── llamacpp_bench/
│   ├── ollama_bench/
│   ├── tinystories_inference/
│   ├── smollm2_inference/
│   ├── llama_inference/
│   ├── deepseek_inference/
│   ├── qwen_inference/
│   ├── glm_inference/
│   ├── phi_inference/
│   ├── mistral_inference/
│   ├── whisper_inference/
│   ├── stable_diffusion_bench/
│   ├── moe_inference/
│   ├── rag_pipeline/
│   ├── cot_reasoning/
│   ├── multi_agent_bench/
│   ├── sdxl_inference/
│   ├── gptneox_train/
│   ├── dlrm_inference/
│   ├── gnn_inference/
│   ├── gptj_inference/
│   ├── retinanet_inference/
│   └── unet3d_inference/
├── cmd/
│   └── gpubench/                   # gpubench CLI (Go)
└── docs/                          # Detailed specifications
    ├── cli_design.md
    ├── output_protocol.md
    ├── params_format.md
    └── result_sharing.md
```

---

## Tier 1 — Microbenchmarks

The metric column names downstream quantities. See [measurement interpretation](docs/measurement_interpretation.md) for work-count qualification, single-block versus device-wide results, timing resolution, and transfer semantics.

| Benchmark | Metric | Description |
|-----------|--------|-------------|
| `memory_bandwidth` | GB/s | Device-to-device copy sweep; host-transfer sweeps use `pcie_bandwidth` |
| `fp32_throughput` | GFLOPS | Single-precision FP32 FMA throughput (declared grid: one block) |
| `fp64_throughput` | GFLOPS | Double-precision FP64 FMA throughput (declared grid: one block) |
| `fp16_throughput` | GFLOPS | Half-precision FP16 FMA throughput (declared grid: one block) |
| `int32_throughput` | GIOPS | Integer INT32 multiply-add throughput (declared grid: one block) |
| `tensor_throughput` | cycles/instruction | [Tensor-core `mma.sync` and `wgmma` throughput and latency](tier1/tensor_throughput/cuda/README.md), CUDA only |
| `pointer_chasing_scalar` | ns | L1/L2/global cache latency via pointer-chasing |
| `pointer_chasing_vector` | ns/dependent wave step | [Primed dependent vector memory latency on gfx942](tier1/pointer_chasing_vector/hip/README.md); [CUDA version](tier1/pointer_chasing_vector/cuda/README.md) |
| `instruction_pointer_chase` | ns/dependent hop | [Dependent branch latency versus code footprint on gfx942](tier1/instruction_pointer_chase/hip/README.md) |
| `instruction_startup` | ns, cycles | [Empty-dispatch first issue with matched PC conditioners](tier1/instruction_startup/hip/README.md) |
| `instruction_page_chase` | ns/traversal | [Fixed-work branch chain distributed across virtual code regions](tier1/instruction_page_chase/hip/README.md) |
| `instruction_fetch_layout` | ns/dispatch | [Two synchronized launches of one GEMM setup at eight code offsets](tier1/instruction_fetch_layout/hip/README.md) on MI300X |
| `instruction_fetch_interference` | ns | [Matched hot and cold instruction streams sharing a workgroup](docs/gfx942_diagnostics.md#instruction-fetch-interference) |
| `memory_return_interference` | ns | [Scalar and vector load interference across lanes, waves and workgroups](tier1/memory_return_interference/hip/README.md) |
| `mfma_issue` | ns/instruction | [FP16, BF16 and FP8 matrix instructions with one or four accumulator chains](docs/gfx942_diagnostics.md#mfma-issue) |
| `scalar_atomic_service` | ns/operation | [Atomic and load contention versus sector alignment and spacing](docs/gfx942_diagnostics.md#scalar-atomic-service) |
| `scalar_polling` | ns/read | [Coherent scalar reads after host initialization, a store or a decrement](docs/gfx942_diagnostics.md#scalar-polling) |
| `code_fetch_latency` | ns | [Cold launch time versus loop-body code size and loop count](tier1/code_fetch_latency/hip/README.md); derive the fixed dispatch cost, the repeat-pass cost per FMA and the first-pass extra downstream |
| `pcie_bandwidth` | GB/s | PCIe/Thunderbolt host-device transfer bandwidth |
| `mixbench` | GFLOPS/GB/s | Nominal compute/logical-byte intensity sweep |
| `shared_mem_bandwidth` | GB/s | Shared/threadgroup memory bandwidth (single SM/CU) |
| `atomic_operations` | Gattempts/s | [Fixed-attempt contended Add/CAS/Min](tier1/atomic_operations/hip/README.md); CAS includes an atomic read and success bookkeeping |
| `warp_shuffle` | Gops/s | Warp/SIMD shuffle issue rate (single SM/CU, dependent chain) |
| `cache_bandwidth` | GB/s | Cache-hierarchy bandwidth vs working-set size (shared/private modes) |
| `empty_kernel` | µs | Empty-dispatch GPU event interval and host bracket time |
| `dispatch_variants` | µs/sequence | [Sum of synchronized dispatch durations](tier1/dispatch_variants/hip/README.md) versus launch count for six gfx942 controls and a nine-point stencil |
| `instruction_sequence` | ns/iteration | [Matched gfx942 producer/consumer pairs](tier1/instruction_sequence/hip/README.md) with a controlled instruction gap and register dependencies, AMD ROCm only |
| `instruction_cost` | ns/instruction | [Hand-written gfx942 assembly loop](tier1/instruction_cost/hip/README.md) of one repeated instruction; [CUDA version](tier1/instruction_cost/cuda/README.md) |
| `loop_wait` | ns/iteration | [The `instruction_cost` loop in other layouts](tier1/loop_wait/hip/README.md), one change each and one combination: loop-head alignment, loop-control position or a scalar-register operand; AMD ROCm only |
| `strided_read` | µs/dispatch | [One-workgroup gfx942 strided dword reads](tier1/strided_read/hip/README.md) across wave counts and lane strides; [CUDA version](tier1/strided_read/cuda/README.md) |
| `strided_write` | µs/dispatch | [One-workgroup gfx942 strided dword stores](tier1/strided_write/hip/README.md) across wave counts, lane strides and shared or private wave regions; [CUDA version](tier1/strided_write/cuda/README.md) |
| `cu_loop`, `cu_grid`, `cu_vmem` | µs/dispatch | [CU loop, grid and grouped VMEM scaling](common_hip/cu_issue/README.md), using hand-written gfx942 kernels and matched controls; CUDA versions: [cu_loop](tier1/cu_loop/cuda/README.md), [cu_grid](tier1/cu_grid/cuda/README.md), [cu_vmem](tier1/cu_vmem/cuda/README.md) |
| `natural_workgroup_placement` | register IDs/workgroup | [Raw leader-wave hardware and XCC IDs](tier1/natural_workgroup_placement/hip/README.md) for linear and cubic grids |
| `l2_index_placement` | ns/load | [XOR tile ring with independently selected backing windows](tier1/l2_index_placement/hip/README.md) |
| `l2_index_probe` | ns/load | [Dependent reads with contrasting candidate L2 index patterns](tier1/l2_index_probe/hip/README.md) |
| `sequential_memory_scan` | ns/dword | [One-lane sequential reads at 128-byte intervals after a host copy or GPU read/write](tier1/sequential_memory_scan/hip/README.md); [CUDA version](tier1/sequential_memory_scan/cuda/README.md) |
| `h2d_overwrite` | µs/dispatch | [First and second GPU reads after a pinned host overwrite](tier1/h2d_overwrite/hip/README.md) with disjoint-copy and sweep controls |
| `global_memory_concurrency` | µs/dispatch | [Full-line read/write streams](tier1/global_memory_concurrency/hip/README.md) across payload sizes and offered workgroups, with matched controls; [CUDA version](tier1/global_memory_concurrency/cuda/README.md) |
| `xcd_line_handoff` | µs/dispatch | [Producer and consumer handoff](tier1/xcd_line_handoff/hip/README.md) with one, two or four writer workgroups per line, a separate-buffer control, and rotated 4 or 8 KiB chunks with read, write and in-place read/write consumers |
| `wide_memory` | ns/round | [Matched gfx942 dword-vector reads and writes](tier1/wide_memory/hip/README.md) across five widths, lane strides and wave counts; [CUDA version](tier1/wide_memory/cuda/README.md) |
| `store_ack_latency` | ns/dispatch | [Store burst size versus wave-clock span](tier1/store_ack_latency/hip/README.md) for one to seven waves writing disjoint 512 KiB buffers at two base offsets on MI300X |
| `memory_level_bandwidth` | µs/dispatch | [Streaming dwordx4 reads and writes](tier1/memory_level_bandwidth/hip/README.md) over 8, 128 and 320 MiB, for the L2, MALL and HBM capacities, with one workgroup per CU from 1 to 304 CUs and a device-scope (sc1) policy; [CUDA version](tier1/memory_level_bandwidth/cuda/README.md) |
| `sustained_memory` | logical GB/s | [Single-CU packed dwordx4 bandwidth](tier1/sustained_memory/hip/README.md) across drain intervals, ring sizes and wave counts; [CUDA version](tier1/sustained_memory/cuda/README.md) |
| `strided_store_arbitration` | µs/dispatch | [Private-line phase and workgroup placement](tier1/strided_store_arbitration/hip/README.md) on gfx942, with per-wave physical CU IDs and loop overlap |
| `grouped_memory_access` | ns/group | [One-wave gfx942 load/store group timing](tier1/grouped_memory_access/hip/README.md) versus the number of instructions between waits; [CUDA version](tier1/grouped_memory_access/cuda/README.md) |

---

## Tier 2 — Application Benchmarks

| Suite | Benchmark | Description |
|-------|-----------|-------------|
| SHOC | `shoc_fft` | Fast Fourier Transform |
| SHOC | `shoc_gemm` | Dense matrix multiplication |
| SHOC | `shoc_reduction` | Parallel reduction |
| SHOC | `shoc_scan` | Parallel prefix sum (scan) |
| SHOC | `shoc_sort` | Parallel sort |
| SHOC | `shoc_spmv` | Sparse matrix-vector multiply |
| SHOC | `shoc_stencil2d` | 2D stencil computation |
| SHOC | `shoc_triad` | Stream triad (a = b + α·c) |
| PolyBench | `polybench_2dconv` | 2D convolution |
| PolyBench | `polybench_3mm` | Three matrix multiplications |
| PolyBench | `polybench_atax` | Matrix transpose and vector multiply |
| PolyBench | `polybench_bicg` | BiCG sub-kernel of BiCGStab solver |
| PolyBench | `polybench_fdtd2d` | 2D Finite-Difference Time-Domain |
| PolyBench | `polybench_gemm` | General matrix multiplication |
| PolyBench | `polybench_gramschmidt` | Gram-Schmidt decomposition |
| PolyBench | `polybench_jacobi2d` | 2D Jacobi stencil |
| PolyBench | `polybench_mvt` | Matrix-vector product and transpose |
| PolyBench | `polybench_2mm` | Two matrix multiplications |
| PolyBench | `polybench_3dconv` | 3D convolution |
| PolyBench | `polybench_correlation` | Correlation computation |
| PolyBench | `polybench_syr2k` | Symmetric rank-2k update |
| Rodinia | `rodinia_backprop` | Back-propagation training |
| Rodinia | `rodinia_bfs` | Breadth-first search |
| Rodinia | `rodinia_gaussian` | Gaussian elimination |
| Rodinia | `rodinia_hotspot` | Thermal simulation |
| Rodinia | `rodinia_kmeans` | K-means clustering |
| Rodinia | `rodinia_lud` | LU decomposition |
| Rodinia | `rodinia_nw` | Needleman-Wunsch sequence alignment |
| Rodinia | `rodinia_pathfinder` | Dynamic programming pathfinder |
| Rodinia | `rodinia_srad` | Speckle Reducing Anisotropic Diffusion |
| Rodinia | `rodinia_hotspot3d` | 3D thermal simulation |
| Rodinia | `rodinia_lavamd` | Molecular dynamics (Lennard-Jones) |
| Parboil | `parboil_histogram` | Histogram computation |
| Parboil | `parboil_sgemm` | Single-precision GEMM |
| Parboil | `parboil_spmv` | Sparse matrix-vector multiply |
| Parboil | `parboil_stencil` | 3D stencil computation |
| Parboil | `parboil_cutcp` | Coulombic potential (cutoff) |
| Parboil | `parboil_lbm` | Lattice-Boltzmann method fluid simulation |
| Other | `cuda_transpose` | Optimized matrix transpose |
| HeteroMark | `heteromark_aes` | AES-256 encryption |
| HeteroMark | `heteromark_fir` | FIR (Finite Impulse Response) filter |
| CUDA SDK Extended | `cuda_nbody` | N-body gravitational simulation |
| CUDA SDK Extended | `cuda_convolution_separable` | Separable 2D convolution |
| CUDA SDK Extended | `cuda_scan_large` | Work-efficient parallel prefix sum |
| [Unresolved attribution](tier2/tango_blackscholes/hip/README.md#provenance--fidelity) | `tango_blackscholes` | Black-Scholes option pricing (legacy Tango identifier) |
| [Unresolved attribution](tier2/tango_binomial_options/hip/README.md#provenance--fidelity) | `tango_binomial_options` | American put option pricing (legacy Tango identifier) |
| NPB-GPU | `npb_ep` | Embarrassingly Parallel (EP) |
| NPB-GPU | `npb_is` | Integer Sort (IS) |
| NPB-GPU | `npb_cg` | Conjugate Gradient (CG) |
| NPB-GPU | `npb_mg` | Multigrid (MG) |
| Altis | `altis_cfd` | Computational Fluid Dynamics (Euler solver) |
| Altis | `altis_particlefilter` | Particle Filter (SIR Monte Carlo localization) |
| Altis | `altis_raytracing` | Simple ray tracing (Phong shading) |
| Altis | `altis_gups` | Giga Updates Per Second (random memory access) |
| Lonestar GPU | `lonestar_sssp` | Single-Source Shortest Path (Bellman-Ford) |
| Lonestar GPU | `lonestar_bh` | Barnes-Hut N-body (2D quadtree approximation) |
| Graph Analytics | `graph_pr` | PageRank (pull-based iterative) |
| Graph Analytics | `graph_tc` | Triangle Counting (sorted adjacency intersection) |
| Graph Analytics | `graph_cc` | Connected Components (label propagation) |
| Chai | `chai_hsto` | Histogram (shared memory privatization) |
| Chai | `chai_cedd` | Chai CEDD (four-stage byte pipeline) |

---

## Tier 3 — Library Benchmarks

| Benchmark | Library | Description |
|-----------|---------|-------------|
| `cublas_sgemm` | cuBLAS | Single-precision GEMM |
| `cublas_dgemm` | cuBLAS | Double-precision GEMM |
| `cublas_hgemm` | cuBLAS | Half-precision GEMM |
| [`aiter_rmsnorm`](tier3/aiter_rmsnorm/) | AITER OPUS (ROCm) | RMS normalization with optional out-of-place residual addition on MI300X and MI355X |
| [`aiter_flash_attention`](tier3/aiter_flash_attention/) | AITER (ROCm) | BF16 causal prefill with shared or per-head K/V on MI300X and MI355X |
| [`aiter_paged_attention`](tier3/aiter_paged_attention/) | AITER (ROCm) | BF16 GQA8 decode from paged K/V caches on MI300X and MI355X |
| [`aiter_moe_topk`](tier3/aiter_moe_topk/) | AITER (ROCm) | BF16 softmax MoE routing to two experts per token on MI300X and MI355X |
| [`aiter_per_token_quant`](tier3/aiter_per_token_quant/) | AITER (ROCm) | Dynamic per-token BF16 quantization to FP8 (FNUZ on gfx942, OCP on gfx950) or INT8 |
| [`aiter_rope`](tier3/aiter_rope/) | AITER (ROCm) | Cached NEOX rotary positions on MI300X and MI355X |
| [`aiter_silu_and_mul`](tier3/aiter_silu_and_mul/) | AITER (ROCm) | SiLU gate times up projection on MI300X and MI355X |
| [`miopen`](tier3/miopen/) | MIOpen (ROCm) | FP32 Conv2D, Conv3D and spatial BatchNorm inference on MI300X and MI355X |
| [`rocprim`](tier3/rocprim/) | rocPRIM (ROCm) | UInt32 reduction, inclusive scan, radix sort and histogram on MI300X and MI355X |
| [`rocsparse`](tier3/rocsparse/) | rocSPARSE (ROCm) | FP32 CSR SpMV, SpMM and numeric SpGEMM on MI300X and MI355X |
| [`rocfft`](tier3/rocfft/) | rocFFT (ROCm) | FP32 complex 1D, 2D and 3D forward transforms on MI300X and MI355X |
| [`rocblas`](tier3/rocblas/) | rocBLAS (ROCm) | FP32 GEMV, strided batched GEMV and FP64 GEMM on MI300X and MI355X |
| [`hipblaslt_gemm`](tier3/hipblaslt_gemm/) | hipBLASLt (ROCm) | GEMM, bias, bias + GELU, and strided batches on MI300X and MI355X |
| `cublas_gemv` | cuBLAS | Matrix-vector multiplication |
| `cublas_batched_gemm` | cuBLAS | Batched GEMM |
| `cudnn_conv` | cuDNN | Convolution (forward + backward) |
| `cudnn_batchnorm` | cuDNN | Batch normalization |
| `cufft_1d` | cuFFT | 1D Fast Fourier Transform |
| `cufft_2d` | cuFFT | 2D Fast Fourier Transform |
| `cusparse_spmv` | cuSPARSE | Sparse matrix-vector multiply |
| `cutlass_gemm` | CUTLASS | Template-based GEMM |

---

## Tier 4 — Alternative Languages

| Benchmark | Language/Framework | Description |
|-----------|-------------------|-------------|
| `babelstream` | OpenCL/HIP/SYCL | BabelStream memory bandwidth (multi-backend) |
| [`dsl`](tier4/dsl/) | Triton, TLX, FlyDSL | 13 native workloads compiled offline for gfx942 and gfx950 |
| `triton_vector_add` | Triton | Vector addition kernel |
| `triton_gemm` | Triton | Matrix multiplication kernel |
| `triton_softmax` | Triton | Fused softmax kernel |
| `triton_layer_norm` | Triton | Fused layer normalization kernel |
| `triton_dropout` | Triton | Fused dropout kernel |
| `triton_flash_attention` | Triton | Flash attention kernel |

---

## Tier 5 — ML Workloads

| Benchmark | Framework | Description |
|-----------|-----------|-------------|
| `resnet50_train` | PyTorch | ResNet-50 training throughput |
| `resnet50_infer` | PyTorch | ResNet-50 inference latency and throughput |
| `bert_inference` | PyTorch | BERT inference latency |
| `nanogpt_train` | PyTorch | NanoGPT training throughput |
| `gpt2_generate` | PyTorch | GPT-2 text generation throughput |
| `vit_inference` | PyTorch | Vision Transformer inference |
| `sdpa_bench` | PyTorch | Scaled dot-product attention benchmark |
| `torch_compile_bench` | PyTorch | torch.compile vs eager mode comparison |
| `vllm_offline` | vLLM | Offline batch inference with PagedAttention |
| `llamacpp_bench` | llama.cpp | llama.cpp subprocess inference throughput |
| `ollama_bench` | Ollama | Ollama HTTP API inference throughput |
| [`tinystories_inference`](tier5/llama_common/) | Native HIP | TinyLlamas Stories260K to Stories110M, prefill and greedy decode on gfx942 and gfx950 |
| [`smollm2_inference`](tier5/llama_common/) | Native HIP | SmolLM2 135M and 360M, prefill and greedy decode on gfx942 and gfx950 |
| `llama_inference` | PyTorch/Transformers | Llama 3.1 prefill, miniature (dense decoder) |
| `deepseek_inference` | PyTorch/Transformers | DeepSeek-V4-Flash prefill, miniature (MoE, compressed sparse attention) |
| `qwen_inference` | PyTorch/Transformers | Qwen4-35B-A3B prefill, miniature (MoE, linear + full attention) |
| `glm_inference` | PyTorch/Transformers | GLM-5.3 prefill, miniature (MoE, latent sparse attention) |
| `phi_inference` | PyTorch | Microsoft Phi model inference (GQA) |
| `mistral_inference` | PyTorch/Transformers | Ministral 3 prefill, miniature (dense decoder) |
| `gpt_oss_inference` | PyTorch/Transformers | gpt-oss-20b prefill, miniature (MoE, sliding-window + full attention) |
| `bert_finetune` | PyTorch | BERT fine-tuning (forward + backward + optimizer) |
| `whisper_inference` | PyTorch | OpenAI Whisper audio model inference |
| `stable_diffusion_bench` | PyTorch/Diffusers | Stable Diffusion UNet denoising loop |
| `moe_inference` | PyTorch | Mixture-of-Experts transformer inference (4 experts, top-2 gating) |
| `rag_pipeline` | PyTorch | RAG pipeline: encoder + retriever + generator (1000 docs) |
| `cot_reasoning` | PyTorch | Chain-of-Thought multi-step reasoning generation |
| `multi_agent_bench` | PyTorch | Multi-agent LLM pipeline (3 agents, sequential) |
| `sdxl_inference` | PyTorch/Diffusers | SDXL-style UNet denoising loop (20 steps) |
| `gptneox_train` | PyTorch/Transformers | GPT-NeoX training (forward + backward + optimizer) |
| `dlrm_inference` | PyTorch | DLRM (Deep Learning Recommendation Model) inference |
| `gnn_inference` | PyTorch | GNN (Graph Neural Network) inference with R-GAT proxy |
| `gptj_inference` | PyTorch | GPT-J architecture autoregressive generation |
| `retinanet_inference` | PyTorch | RetinaNet object detection inference |
| `unet3d_inference` | PyTorch | 3D U-Net medical image segmentation inference |

---

## How to Build

### Prerequisites

- GNU Make ≥ 3.81
- **NVIDIA (CUDA):** CUDA Toolkit ≥ 11.6 (with `nvcc`) and a C++17-capable host compiler. Builds default to `-arch=native` (the GPU present at compile time); override with `make CUDA_ARCH=sm_80` when cross-compiling or building on a GPU-less node.
- **AMD (ROCm):** ROCm ≥ 5.0 (with `hipcc`) installed at `/opt/rocm`

### Platform Detection

The build system auto-detects the platform at build time:

| Condition | Platform selected |
|-----------|------------------|
| `/opt/rocm/bin/hipcc` exists | `rocm` |
| Otherwise | `cuda` |

You can override detection by passing `PLATFORM` explicitly.

### Build Steps

```bash
# Clone the repository
git clone https://github.com/sarchlab/gpu_benchmarks.git
cd gpu_benchmarks

# Build everything (auto-detect platform)
make

# Build with explicit platform
make PLATFORM=cuda    # NVIDIA GPU
make PLATFORM=rocm    # AMD GPU

# Build only a specific tier
make tier1
make tier2

# Clean all build artifacts
make clean
```

---

## gpubench CLI

The suite ships with `gpubench`, a Go CLI tool that discovers, compiles, runs, and validates all benchmarks. Results are stored in an SQLite database.

```bash
# Build the CLI
go build -o gpubench ./cmd/gpubench

# Or use Make (builds automatically when needed)
make list
```

### Commands

| Command | Description |
|---------|-------------|
| `list` | List discovered benchmarks |
| `compile` | Compile C++ benchmarks (Tier 1–3) |
| `run` | Run benchmarks with parameter sweeps; store results in SQLite |
| `validate` | Validate all `params.json` files |
| `info` | Display detected platform information |

### Quick Start

```bash
# Build the CLI binary
go build -o gpubench ./cmd/gpubench

# List all benchmarks
./gpubench list

# List benchmarks in a specific tier
./gpubench list --tier 1

# Show detected platform info
./gpubench info

# Compile all C++ benchmarks (auto-detect platform)
./gpubench compile

# Validate every params.json
./gpubench validate

# Run all benchmarks (7 reps, results → results.db)
./gpubench run

# Run a single benchmark with 3 reps
./gpubench run --benchmark shoc_gemm --reps 3

# Run only Tier 1 benchmarks
./gpubench run --tier 1

# Preview the execution plan without running
./gpubench run --dry-run

# Override scaling parameter values
./gpubench run --benchmark fp32_throughput --scaling-values 64,256,1024

# Use only default non-scaling parameter values
./gpubench run --sweep-non-scaling=false

# Enable the optional warmer for benchmarks that support it
./gpubench run --vector-add-warmup true

# Repeat each benchmark process N times (fresh process each rep)
./gpubench run --reps 5

# Ground truth from CUDA events, Nsight Systems and Nsight Compute in one
# session; ncu's measured SM clock is checked against 1755 MHz (ncu needs
# profiling enabled for non-root users)
./gpubench run --reps 5 --profilers event,nsys,ncu --db gt.db --resume
```

### Makefile Shortcuts

```bash
make list       # ./gpubench list
make validate   # ./gpubench validate
make run        # ./gpubench run
make info       # ./gpubench info
```

### JSON-Lines Output Protocol

Benchmarks communicate results to the CLI via **JSON-lines on stdout** — one JSON object per line. Human-readable messages go to stderr.

| Message type | Purpose |
|-------------|---------|
| `kernel` | One accumulated timing record per kernel name (`name`, `time_ms`, `params`) |
| `summary` | Sum of kernel GPU times (`total_time_ms`); optional `metrics` for legacy/higher-tier producers |
| `error` | Fatal or warning-level error report |
| `info` | Optional metadata, accepted but discarded by the parser; not stored or exported |

Minimal valid stdout for one complete `polybench_gemm` execution, with illustrative timing values and optional fields omitted (derived metrics are computed downstream):

```jsonl
{"type":"kernel","name":"polybench_gemm_kernel","time_ms":0.234,"params":{"size":256}}
{"type":"summary","total_time_ms":0.234}
```

### SQLite Results Database

Parsed run results are stored in `results.db` (override with `--db`). The schema contains five tables:

| Table | Contents |
|-------|----------|
| `platforms` | Hardware/software environment (GPU model, driver, OS, etc.) |
| `sessions` | One row per `gpubench run` invocation |
| `runs` | One row per (benchmark × parameter config × repetition) |
| `kernel_results` | One accumulated record per kernel name in each successful run |
| `metrics` | Optional legacy/higher-tier metrics supplied in `summary` events |

Query example — minimum total GPU time across fresh-process repetitions, keeping each session and complete configuration separate:

```sql
SELECT r.session_id, r.scaling_param_name, r.scaling_param_value,
       r.non_scaling_params_json, MIN(r.total_time_ms) AS min_total_ms
FROM runs r
WHERE r.benchmark = 'polybench_gemm' AND r.status = 'ok'
GROUP BY r.session_id, r.scaling_param_name, r.scaling_param_value,
         r.non_scaling_params_json
ORDER BY r.session_id, CAST(r.scaling_param_value AS INTEGER);
```

Use the selected run’s kernel breakdown when analyzing this minimum; per-kernel minima from different runs do not describe one algorithm execution. See [the schema examples](docs/schema.sql) for selecting the complete run.

### Parameterization (`params.json`)

Every benchmark directory contains a `params.json` that describes the benchmark identity, its scaling parameter (a nonempty sweep; ≥ 10 values is advisory), optional non-scaling parameters, and expected kernel names.

The CLI passes parameters to benchmarks via environment variables:

```bash
BENCH_PARAM_matrix_size=1024 BENCH_PARAM_block_size=16 ./benchmark
```

### Exit Codes

| Code | Meaning |
|------|---------|
| 0 | All runs passed |
| 1 | Some runs failed (results still saved) |
| 2 | CLI usage error |
| 3 | No benchmarks matched filters |
| 4 | Database error |
| 130 | Interrupted (Ctrl+C) — partial results saved |

---

## Reference Documents

- [`docs/cli_design.md`](docs/cli_design.md) — Full CLI command reference
- [`docs/output_protocol.md`](docs/output_protocol.md) — JSON-lines output protocol specification
- [`docs/params_format.md`](docs/params_format.md) — `params.json` format specification
- [`docs/result_sharing.md`](docs/result_sharing.md) — Result export guide (JSON format spec)
- [`benchmark_report.md`](benchmark_report.md) — Research report: benchmark selection and rationale

---

## Hardware diagnostics

The [MI300X writeback interference diagnostic](diagnostics/mi300x_writeback/) uses independent waves to time an unrelated read during a candidate dirty eviction. It is run separately from the standard benchmark sweeps.

## License

See [LICENSE](LICENSE) for details.
