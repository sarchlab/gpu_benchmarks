# Store Ack Latency on MI300X

How much write latency can a wave hide by issuing more stores before it waits?
The **X axis is the burst length K**. Compare the wave-clock span in ns for a
fixed number of waves and a fixed starting offset. Increasing K reduces the
number of waits and loop branches at constant payload volume. Expect gains
to flatten when another stage limits progress. Other waves can hide a wait
or compete for the same resources.

## Kernel and address range

One workgroup contains W full wave64 waves on a naturally selected CU.
The gfx942 kernel reserves 64 KiB LDS. It shares the default-scope write
path of [Memory Level Bandwidth](../../memory_level_bandwidth/hip/README.md).
The group ID is always zero, so the assembly's group stride of four waves
does not affect indexing. Only the workgroup limit in the metadata needs
to accommodate 448 threads.

Each `global_store_dwordx4` writes 16 bytes per lane or 1 KiB per wave.
Each store is followed by four scalar address-update instructions. After K
stores the wave executes `s_waitcnt vmcnt(0)` before issuing the next batch.
There is a final drain before exit. No payload instruction sets sc0, sc1 or
nt. No inter-wave barrier is inserted.

With a 2 MiB aligned GPU virtual base B, wave w starts at
`B + offset_bytes + w × kib_per_wave × 1024`. The lane index selects a
16-byte vector within the slab. Each wave wraps within its own range.
At the default size and sweep count this gives 32,768 stores and 32 MiB
of logical writes per wave. Both offsets use the same allocation and copy
sizes. The base, physical address, XCD and shader engine can change across
processes. The offset probes address dependence without assigning a
physical partition or a near/far label.

The manifest pairs every burst with all wave counts and offsets, giving
**7 × 7 × 2 = 98 calibration configurations**. Pass the following parameters
to the executable with the `BENCH_PARAM_` prefix.

| Parameter | Calibration | Direct run |
| --- | --- | --- |
| `burst` | 1, 2, 4, 8, 16, 32, 64 | Same set, default 8 |
| `waves` | 1–7 | Same range, default 1 |
| `offset_bytes` | 0, 2048 | Same set, default 0 |
| `kib_per_wave` | 512 | 1–16384 |
| `sweeps` | 64 | 1–65535 |
| `workgroups` | 1 | 1 only |
| `vector_add_warmup` | false | false or true |

## Build and measure

Use a clean checkout with the [wave-clock prerequisites](../../../docs/amd_wave_clock.md#running)
and the Go version in `go.mod`. Run from the repository root.

```sh
export GPUBENCH_ARCH=gfx942
make -C tier1/store_ack_latency/hip PLATFORM=rocm all check-isa
go build -o gpubench ./cmd/gpubench
./gpubench collect-dispatches --calibration --plan --benchmark store_ack_latency
GPUBENCH_TIMER=wave-clock python3 scripts/collect_rocm.py --gpu 0 \
  --benchmark store_ack_latency --reps 5 --cpu-verify on \
  --vector-add-warmup false --output store-ack-run
```

The ISA check disassembles all seven code objects. It checks the tile,
address updates, loop, guarded tail, waits, scope bits and LDS reservation.
The host initializes device buffers by copy and performs no cache flush.
There is no primer. It waits for the single dispatch with a HIP event, then
checks every payload word against its lane pattern, both guards, untouched
padding and the unused checksum buffer. Repeated sweeps write the same
values, so validation of the final contents alone cannot count sweeps.

The primary metric is the median of five independent processes at the
target launch position in `store-ack-run/collection/medians.jsonl`. Each
sample spans the earliest first wave clock to the latest final wave clock.
Keep the archived code objects and hashes for replay. Allocation, copies,
host synchronization and CPU verification are outside that span. Ordinary
runs report HIP event times. Neither timing isolates a single store
acknowledgement. For that diagnostic, analyze the individual waits in a
separate Advanced Thread Trace capture.
