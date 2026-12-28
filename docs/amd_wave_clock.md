# AMD calibration with wave clocks

This protocol measures execution inside the instrumented AMDGPU kernel. It
supports wave64 on MI300X (gfx942) and MI355X (gfx950). Validate each GPU
on hardware before promoting a new reference. The offline tests check
generation and decoding. They cannot establish hardware accuracy.

## Measurement

Each physical kernel dispatch yields one integer number of nanoseconds.
Each wave reads `s_memrealtime` before its original body, waits for outstanding
memory operations at the exit and reads the clock again. One lane then stores
the two 64-bit readings in its own transient slot. The collector requires a
complete set of valid records before computing

```text
duration_ns = (max(end_tick) - min(start_tick)) * 10
```

The wall clock runs at 100 MHz independently of the GFX clock. The tool checks
the agent's reported timestamp frequency. The span excludes inter-dispatch
gaps and work before the earliest start and after the latest end. A probe's
register pressure, waits, stores, and effects on subsequent waves and
dispatches can still affect this measurement. Compare with the exact same
instrumented code on the simulator. A clocked timing and a profiler timing
describe different intervals.

The default is five repetitions per configuration. Pair by benchmark,
configuration and physical launch position in submission order. Check kernel
identity, geometry, dynamic resources and warmup mode across repetitions and
take the median at each position. Two launches with the same symbol remain
separate. For a repeated experiment use the same plan, toolchain, clock
setting and GPU. Use an odd repeat count for smaller smoke tests.

Both `wave-clock` and `rocprofv3` calibration start a fresh benchmark process
for every configuration and repetition. Five repetitions of two cases run
ten processes. A process executes the entire workload, including its original
primers, synchronization and verification. This prevents reuse of a prior
sample's HIP context or buffers. Hardware state can persist across processes.

Tier 3 keeps each one-row plan in `case-<catalog ID>/` and raw logs and
traces in its `rep-<N>/` subdirectories. Tier 4 and 5 use a separate
`trace-<ID>-r<N>-*/` directory per process. Each process reports its own
first repetition. The collectors validate each local trace and assign
the campaign repetition number before reducing matching launches.
Keep previous shared-process measurements in separate output directories.

The generic ledger includes setup, primers, markers and ROCclr copy kernels.
The benchmark-specific export selects the measured launches, including the
second pointer chase after its primer. Replay those primers to establish the
same cache state. The PCIe host-transfer benchmark uses its original transfer
timing, tagged `transfer`. Copy kernels such as `__amd_rocclr_copyBuffer`
on ROCclr application queues appear as individual dispatches. Pure DMA has
no wave samples. ROCr can use internal blit queues outside the public
queue API. Those utilities are outside this protocol. Keep SDMA enabled.
The collector rejects `HSA_ENABLE_SDMA=0`.

## Running

Use a clean Linux ROCm build for each target. Rebuild from scratch when
switching architectures. Make does not track the target variable when
deciding if an embedded code object needs recompilation. The reference workflow uses
ROCm 10.2 with ROCr tool headers, HIP, the ROCm LLVM tools
(`llvm-mc`, `llvm-objdump`, `ld.lld`), GNU binutils `c++filt`, Python 3.10+, C++17,
OpenSSL development headers and the dependencies of the chosen benchmark.
On Ubuntu install `libssl-dev`, `binutils` and the Python packages below.
Build the selected benchmarks and any dedicated bundles for the same target.

```sh
python3 -m pip install -r common_hip/wave_clock/requirements.txt
export GPUBENCH_ARCH=gfx942     # gfx950 on MI355X
export GPUBENCH_LLVM=/opt/rocm/lib/llvm/bin
mkdir -p campaign
export GPUBENCH_CLOCK_OBJECTS="$PWD/campaign/objects"
python3 scripts/collect_rocm.py --output campaign/native --cpu-verify on \
    --benchmark dispatch_variants --case-ids 1,4,8
```

The output parent must exist. The host collector can set and restore GFX
limits and select a GPU. See `--gpu` and `--clock-mhz`. The default compact plan
and optional cache-line sweep apply to both GPU models. Use
`gpubench collect-dispatches --calibration --mi300x-compact --plan` to inspect
the plan, with the same benchmark filters as collection. For a subset,
`--case-ids` accepts strictly increasing one-based rows from the single
benchmark plan. The subset keeps those original row numbers as `source_case`.
The Go command does not change device clocks.

MI300X [Empty Kernel](../tier1/empty_kernel/hip/README.md#mi300x-wave-clock-calibration)
uses two HIP stream indices for every single and consecutive launch case.
The default sweep has 4,182 cases including the two dedicated relaunch
collections. Direct AQL is a separate diagnostic. Keep the per-process
`queue_order.csv` files with the raw traces. MI355X retains its original plan.

The same protocol is available in the special empty-kernel, direct AQL,
block-handoff, stride and instruction diagnostic collectors. To measure a
separate Tier 3–5 sweep, first follow that workload's build, library and input
preparation instructions. Use architecture-specific images and weights.
For instance, gfx950 uses OCP FP8, while gfx942 uses FNUZ.
Use the same `GPUBENCH_ARCH` and `FLYDSL_GPU_ARCH` for DSL compilation.
The MI355X AITER specialization at the CU-count threshold is still
unverified. The validator requires a recognized specialization and geometry.
Check the actual selected kernel on MI355X before using those references. The verified v1.4
MI300X DSL bundle is accepted only by its exact sealed index digest. Its
catalog, case values and image hashes are still checked.

```sh
make -C tier3/hipblaslt_gemm PLATFORM=rocm
python3 scripts/collect_tier3.py hipblaslt_gemm --output campaign/lt
python3 tier4/dsl/collect.py --bundle "$DSL_BUNDLE" --output campaign/dsl
python3 tier5/llama_common/collect.py --bundle "$LLAMA_BUNDLE" --output campaign/llama
```

Use `--plan` with a subset TSV for a Tier 3 smoke test. A custom benchmark
can run directly under the collector, which captures **one process run**.

```sh
common_hip/wave_clock/collect.py -d campaign/probe -- ./my_hip_benchmark
```

The additional vector-add warmer is off by default. Algorithm-specific
setup, synchronization and verification stay with the benchmark. Ordinary
executions retain their normal timers. Set `GPUBENCH_TIMER=rocprofv3` for
legacy calibration and use a separate output directory. Neither a missing
probe nor an invalid object triggers an automatic change of timing mode.
Avoid loading additional HSA tools into clocked runs.

## Replay and files

Archive the results together with the **entire object directory**. It
defaults to `objects/` under the collection unless `GPUBENCH_CLOCK_OBJECTS`
selects a shared absolute path. Relative overrides are rejected. Only share an object directory within one
trusted collection and tool version. Treat it as executable content.
For `collect_rocm.py --output campaign/native`, the default directory is
`campaign/native/collection/objects`. Other dedicated collectors put it
under their own output directory. Keep `GPUBENCH_ARCH` set to the original
target during resume, reduction and export. When moving shared objects to
another host, set `GPUBENCH_CLOCK_OBJECTS` to their new absolute path before
those steps.

* `clock_kernel_trace.csv` has one duration per physical launch. Use
  `Dispatch_Id` for ordering. `Kernel_Symbol` is the exact byte
  spelling of the symbol, including C++ mangling when present. `Kernel_Name`
  uses GNU `c++filt` for compatibility with existing specialization checks
  and reference names. Each row binds the source and
  clocked SHA-256, architecture, grid, workgroup, group and private segment
  sizes, queue, agent, `Kernarg_Storage` and `Wave_Log_Storage`. The two
  storage fields describe separate allocations. No individual wave traces
  are written to disk.
* The generic collector writes `medians.jsonl` after validating all requested
  cases. Tier 3 also keeps operator and optional runtime-copy results.
  Tier 4 and 5 use their existing `measurements.jsonl` output for positional
  medians. Special collectors retain their native CSV or JSONL layouts.
  `scripts/export_dispatch_reference.py` includes a `replay` entry for each
  clocked launch in template order.
* `<Object_SHA256>.hsaco` is the exact code object loaded into ROCr.
  `<Object_SHA256>.json` describes ABI `wave-clock-v1`. A
  `<source>-<descriptor>-<generator>.idx` file ties the source descriptor
  and generator digest to the selected object and argument layout.
  Verify the hashes and layout before using a result. Only the selected
  symbol in each output image is intended for replay. If present, the
  trailing index pairs match `constant_ranges` in the JSON and specify
  the ELF virtual addresses (`st_value`) of eligible read-only symbols
  relative to the image load base, and their sizes in bytes. Add the
  load base for each executable when reproducing symbol updates.

Reproduce the workload's synchronous `hipMemcpyToSymbol` writes before the
corresponding launches. This includes the CFD far-field variables, CUTCP
neighbor list and repeated K-means centroid updates. Use the same original
kernel arguments from the workload.
Select the per-launch `kernarg_storage` in the measurement. Its first two
components identify CPU or GPU ownership and fine or coarse grain. The
optional `-kernarg` and `-extended` suffixes identify extra HSA pool flags.
Do not infer argument placement from the image. Copy
`copy_size` bytes into a zeroed, aligned kernarg allocation, maintaining
the original argument offsets and preload settings. `original_size` comes
from the metadata, including any padding. The 32-byte little-endian trailer
starts at `align_up(original_size,16)`. Supply the following fields.

| Byte offset in trailer | Type | Value |
| --- | --- | --- |
| 0 | uint64 | Output address in GPU-local coarse-grained memory |
| 8 | uint32 | Workgroups in X |
| 12 | uint32 | Workgroups in X times workgroups in Y |
| 16 | uint32 | Ceiling of threads per workgroup divided by 64 |
| 20 | uint32 | Local size in X |
| 24 | uint32 | Local size in X times local size in Y |
| 28 | uint32 | Zero for simulation, launch stamp for hardware collection |

Allocate the output separately on the dispatch GPU. The new image metadata
and each replay record specify `wave_log_storage` as `gpu-coarse`. Older
objects with `cpu-fine-grained-kernarg` describe a different experiment.
An identical binary hash does not guarantee the same buffer placement.
Use separate object and collection directories for new measurements.
The collector rejects mixed or unmarked timing records. It also checks the
instrumenter digest on resume, reduction and export to exclude images from
the earlier protocol that cleared log blocks. Keep the matching collector
for historical datasets.

A direct store from each wave to CPU memory can make unrelated large grids
run at the same rate, limited by log traffic. A wave writes after reading
its own end tick but can still delay other waves. Moving the destination to
GPU memory removes the per-wave host transfer. The probe itself still
uses instructions, bandwidth and registers.
For simulation, reserve one zeroed 16-byte slot per wave, with X varying
fastest in both the workgroup and thread indices. With the trailer stamp
set to zero, the same binary writes a raw uint64 start and end in ticks.
Read after completion and discard after validation and reduction.
The simulator should reject a different binary, symbol, architecture,
layout, workgroup/grid, incomplete coverage or nonpositive span.

## Implementation boundaries

A ROCr tool is loaded only into the benchmark subprocess. It observes the
actual AQL dispatches from HIP and direct queues and resolves the selected
descriptor in the loaded image. When an application call to
`hsa_executable_load_agent_code_object` succeeds, the tool copies the
loader-reported source ELF before returning. A JIT may otherwise reuse or
free the underlying memory before dispatch. The tool looks up this snapshot
by executable and loaded object. Successful executable destruction removes
the snapshot once all in-flight lookups have released it.
The per-process cap on live source images is 4 GiB, separate from wave
scratch space. Dispatches without an exact source snapshot are rejected.

The clocked object keeps preloaded arguments and the compatible entry.
The instrumenter normally retains the target body address. In a tight text
layout with no room before the code, it can keep the entry in place and
move the body forward 256 bytes. This requires position-independent code,
no preload and descriptor-only read-only data. For a long sparse kernel
whose exits cannot all reach the end of the body, the completion probe
can occupy space in the prologue if every exit can reach it.
A self-contained assembly library can instead supply a standalone selected
kernel with its original relative call offsets. Unsupported resource
layouts, branch ranges, unrecognized images and nonuniform grids fail closed.
Partial final waves in uniform workgroups are supported. Only one descriptor
per generated image is valid for dispatch. Other functions may move as the
instrumenter opens space for the probe. Standalone relinking is limited to known
self-contained assembly entries with zero symbol size. All PC-relative
calls must stay inside the copied body. The tool preserves relative offsets
but cannot prove the targets of arbitrary indirect calls. Nonempty `.data`
and `.bss` sections are rejected. Only zero words or NOPs may follow the
last exit before the next function. When a compiler metadata integer grows, the rewriter can
drop optional annotations for zero spills or `.uniform_work_group_size` to
fit the original note space. These annotations do not change the launch.

The tool mirrors successful synchronous constant writes from the original
executable to the selected clone before its first use and after updates.
The six HIP runners that use this feature notify the tool of the destination
and byte count. Only initialized prefixes of named `.rodata` objects are
eligible. Kernel descriptors, relocation slots and other sections are
excluded. No dynamic addresses or constant values are stored for replay.
Device-mutated globals shared across kernels, asynchronous symbol writes
and concurrent modification during a dispatch are unsupported.

Before HIP starts, the wave-clock collector sets `DEBUG_CLR_AQL_DEV_QUEUE=0`
only in the benchmark subprocess. ROCclr then requests a host AQL packet
ring compatible with the ROCr intercept queue. This lets ROCclr use the
correct memory ordering when publishing GPU-resident kernel arguments.
The collector leaves the kernarg placement policy unchanged. It rejects
unsupported queue flags. Ordinary runs and legacy profiler campaigns retain
their own queue settings. Ring placement can affect submission gaps.

The tool relocates kernargs to append the trailer. It checks host access,
matches the original owner and memory class, and performs device argument
write/readback ordering before submission. A kernel with a null original
pointer and zero argument bytes receives a host trailer. Relocation changes
absolute addresses and can change cache state. On first use in each process
the host resolves and loads the selected image before submitting the batch.
This can delay the first submission of each kernel and reduce overlap with
earlier work. A shared object cache saves rewriting but still requires loading.
For every launch the host prepares an argument buffer and performs the
applicable argument readback. Each launch gets a disjoint range in GPU log
storage. The collector skips the pre-launch clear on both new and recycled
blocks and inserts no delay. Blocks normally hold 4 to 32 MiB, with room for at
most 4096 launches. A larger launch gets its own contiguous block.
The tool checks the allocation owner and pool attributes, and fails if the
requested storage is unavailable. It never falls back to CPU wave stores.
These preparations can change gaps, overlap and cache state even on a
cache hit.

Each hardware dispatch gets a unique nonzero 20-bit number across all queues
in the process. The sequence starts at a random offset and fails after
1,048,575 dispatches. The trailer carries this number in bits 31–12. The
probe XORs the stamp into the high word of the start tick, then stores both
timestamps together as before. This uses the existing trailer load. The
ordinary and lane-save probes apply the XOR after the second read. The
four-SGPR probe applies it just after the first read while the stamp is live.

The host reverses the XOR and requires a nonzero start and a wave duration
in [0, 2^44) ticks (just under 49 hours at 100 MHz). Two different stamps
decode the same start word at least 2^44 ticks apart. Only one can give a
valid duration for the stored end. A missing wave therefore fails validation
if its slot is zero or contains a valid pair from an earlier dispatch in
this process. The randomized starting point reduces the risk of accepting
leftover data from another process. This check cannot rule out arbitrary
uninitialized bytes that happen to encode a valid pair.

The tool retains the original application packets' completion signals and
fence fields. A trailing system-release barrier per intercepted dispatch batch
protects the measurement memory, including when a dispatch has no signal.
The callback only retires completed batches in submission order. Once
all batches writing a sealed block have completed, the tool copies the used
records to a reusable CPU staging buffer in transfers of up to 32 MiB.
It validates each range before recycling the block. Queue teardown drains
all outstanding work, including the final partial block. These barriers and
transfers can change inter-batch overlap. ROCr chooses how to implement
each HSA copy. Readbacks can overlap other unsynchronized
dispatches that are still running. Contention can change their measured
wave spans as well as the gaps between launches.

The per-process scratch limit is
2 GiB including staging and relocated arguments. Reduce batch size if the
outstanding records exceed that budget. No wait for deferred submission
occurs within the callback.
Absolute dispatch boundaries are transient. Clock mode checks that all
enclosed launches fit between the end of the begin marker and the start of
the end marker. Within those bounds it validates submission order and allows
overlapping target intervals. Summed durations may exceed elapsed time.
Permanent timing fields contain only durations. The empty-kernel relaunch
and fence sweeps therefore omit gap measurements in clock mode. Use a
separate `GPUBENCH_TIMER=rocprofv3` campaign to study gaps and fence effects.
Only this legacy mode accepts `--reuse-five`. The native clocked campaign
measures three launches directly and archives their own replay objects.
