# MI300X and MI355X hardware calibration selection

`scripts/collect_rocm.py` uses the compact set when HIP identifies the selected
GPU as MI300X or MI355X. Use `--full` to run
all declared configurations, including the longest atomic contention tests.
The optional cache-line panel extends either mode. Start a new output directory
when the plan changes. The collector checks the plan before resuming.

The Tier 1 and 2 generic collector has the following plan sizes.
The last two columns include the optional cache-line panel.

| Target and timer | Compact | Full | Compact with panel | Full with panel |
| --- | ---: | ---: | ---: | ---: |
| MI300X wave-clock, default | 31,938 | 38,186 | 40,175 | 58,186 |
| MI300X wave-clock, Vector Add warmup enabled | 31,564 | 37,812 | 39,801 | 57,812 |
| MI300X with rocprofv3 | 31,751 | 37,999 | 39,988 | 57,999 |
| MI355X with either timer | 31,637 | 37,885 | 39,874 | 57,885 |

Both MI300X plans include the 98 [Store Ack Latency](../tier1/store_ack_latency/hip/README.md)
configurations and 16 [Instruction Fetch Layout](../tier1/instruction_fetch_layout/hip/README.md)
configurations. Both workloads target gfx942 only.

The default MI300X wave-clock plan pairs each of 187 single-launch
Empty Kernel geometries on streams 2 and 4. With `--vector-add-warmup true`
the suite skips these 374 cases with a warning. Requesting a warmed
`--benchmark empty_kernel` explicitly fails. The
[dedicated HIP collector](../tier1/empty_kernel/hip/README.md#mi300x-wave-clock-calibration)
adds 544 relaunch and 3,264 sequence cases separately, for a total of
4,182 Empty Kernel cases across all three sweeps. Direct AQL stays a
separate diagnostic. MI355X and legacy plans keep 187 single-launch cases.

Case IDs are local to each plan. Match workloads by parameters across
targets and protocols. The Memory Level Bandwidth sweep
offers one workgroup per CU at its largest grid. For `GPUBENCH_ARCH=gfx950`
the calibration plan uses 256 workgroups at that point instead of the
MI300X value of 304. The substitution follows compact selection and case
filtering. The standalone `--benchmark memory_level_bandwidth` plan keeps
its 240 configurations and the same case numbers on both targets.
The parameters record the actual group count.

These counts cover the hardware collector at this revision. The MGPUSim
release catalog also includes other collectors, page and tile panels,
Tier 3–5 and repeated plotting positions. Its configuration count differs.
This selection leaves the release catalog, reference timings and simulator
jobs unchanged. Use common measured workloads and the same warmup protocol
when comparing campaigns. Some reference builders require the full sweep.

## Preview or collect

Preview the exact compact plan offline from the repository root.
Set `GPUBENCH_ARCH=gfx950` for MI355X. The default is gfx942. The generic
Go command only selects this profile with `--calibration --mi300x-compact`.
Remove `--mi300x-compact` for the full plan. Use `--benchmark NAME` to inspect
one benchmark or append `--include-cache-lines` to include that panel.

```sh
go run ./cmd/gpubench collect-dispatches --calibration --mi300x-compact --plan > plan.json
```

On a clock-controlled MI300X or MI355X, choose one of the following campaigns.
The [AMD calibration protocol](amd_wave_clock.md) uses five repetitions
and positional medians of `duration_ns`. Keep the instrumented objects for
replay. MI355X hardware validation is pending.

```sh
python3 scripts/collect_rocm.py --gpu 0 --output compact
python3 scripts/collect_rocm.py --gpu 0 --include-cache-lines --output compact-lines
python3 scripts/collect_rocm.py --gpu 0 --full --output all-declared
```

The CU issue and gfx942 diagnostics scripts use the same selection for their
respective families. Pass `--full` to each script to reproduce the complete
matrix. They are alternative collection paths for those families. The page,
tile and placement passes retain their existing parameters.

## How the selection was made

The three steps below omit 18,011 workloads across 18 benchmarks when the
cache-line panel is included. The first two were checked against the
[MI300X v5.8.0 calibration](https://sarchlab-calibration-report.netlify.app/?run=mgpusim-mi300x-v5.8.0)
at report revision 46688. The collector never reads simulator results or
estimates missing measurements.

1. Omit 4,548 address-swizzled buffer reads and 11,264 cache-line cases.
   Preserve the byte sweep for global reads and all stores. Keep the three
   incomplete address-swizzled series, powers of two and the large strides.
   The optional panel uses shared global reads and shared stores at
   1–256 lines of 128 bytes. Keep the complete single-wave stride grid,
   the first 16 and last eight strides, and eight consecutive strides
   around each multiple of 32. Six strides already occur in the byte panel,
   so the two panels share 480 measurements. The exporter matches them
   by physical parameters.
2. Omit 1,757 individual interior points and seven atomic stress cases.
   For each interior point, interpolation from the retained neighbors was
   within 5% for both hardware and simulator times in the historical data.
   The seven stress cases use one shared address, 4,096 blocks and 512
   operations per thread. The same grid retains 8 and 64 operations.
3. Omit 340 of 400 Mixbench and 95 of 111 remaining CUTCP configurations.
   They repeat one result at a high simulation cost. Mixbench keeps 1, 8 and
   64 MiB with every intensity and workgroup size. In the five-process
   wave-clock reference, its time per MiB changes by at most 7% between
   128 MiB and 4 GiB. CUTCP keeps 5,000 and 20,000 atoms with cutoffs of 8
   and 12 on every lattice.

The [table](../cmd/gpubench/mi300x_deferred.json) lists the exact tuples
from steps 2 and 3. The first column of each tuple is its scaling parameter.
Exclusions use all workload dimensions, independent of case numbering,
repetition count and the vector-add warmup option.

The Memory Level Bandwidth sweep was later reduced to
[240 configurations](../tier1/memory_level_bandwidth/hip/README.md#parameters)
in both plans, so it no longer appears in the table.

Before that change and step 3, the historical comparison retained all 4,225 paired
workloads with a time ratio of at least 1.5 and all 7,858 unpaired configurations. A future hardware
protocol may change those curves. Recheck the omitted points with a full
sweep before carrying the selection to a new measurement protocol or GPU.
The extra `shared_mem_bandwidth` case in the current hardware manifest
(conflict, block size 32, 65,536 iterations) has no historical pair and stays
in both plans.
