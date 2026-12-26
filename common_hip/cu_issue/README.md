# CU issue benchmarks on MI300X

These three Tier 1 benchmarks share hand-written gfx942 assembly and host
validation. Each process times one dispatch. Build a family with
`make -C tier1/cu_loop/hip PLATFORM=rocm all check-isa` (replace `cu_loop`
with the desired name). The resulting executable embeds its family's HSACO.
Every emitted kernel has a stable symbol listed in the family's `params.json`.

| Family | Scaling parameter | Series | Configurations |
| --- | --- | --- | ---: |
| `cu_loop` | 8, 16, 32, 64 rounds | 11 instruction sequences × 1, 4, 16 waves in one workgroup | 132 |
| `cu_grid` | 1, 8, 32, 64, 128, 256, 512, 1024, 4096, 8192 workgroups | Empty, read-like or write-like control. Each workgroup has 256 threads | 30 |
| `cu_vmem` | 8, 16, 32, 64 issue-and-wait groups | Read, write and matched controls × two address patterns × 24 issue shapes | 768 |

**Loop.** Each iteration has a decrement, compare and conditional back edge.
`loop_only` has an empty body. The index variants add four to the accumulator
K times. The address variants increment an index, shift it by two to form a byte
offset, XOR it with the local thread ID, and process an alternating conditional
branch once per round. `compare_branch` contains just the alternating branch and
its conditional increment. Serial variants reuse one accumulator. Independent
variants rotate among four. K=1 is shared by both index variants. A single
dword per wave exports its first lane's final checksum after the loop.

**Grid.** `empty` consists solely of `s_endpgm`. The two controls calculate
four successive dword addresses in each of 16 rounds per wave. The read-like
control also moves its synthetic value to a register and checks it. Both controls
write one checksum per wave, with a private status line per workgroup. Grid size
denotes offered workgroups. Actual execution parallelism depends on placement
and available hardware resources.

**VMEM.** Every workgroup is one full wave. All 64 lanes access the same dword
per instruction. A single wave sweeps K=1 through 16, then 32 and 64; K=1, 4,
16 are also repeated with 8 or 64 simultaneously offered workgroups. Each group
issues K consecutive global instructions before waiting on `vmcnt(0)`. Loads
have separate destination registers. Within each K all four operations reserve
the same number of VGPRs. Larger K can use more VGPRs.

Each workgroup owns a separate 512 KiB region. `reuse` always selects its first
word. `rotate` uses byte offset `(r * 8192) % 524288 + j * 128`, where r is the
zero-based round and j the instruction within it. The active L2 working set
depends on K, round count, and how workgroups are placed; this address pattern
does not guarantee a particular cache hit level. The controls preserve traversal,
waits and the loop; the read control supplies the expected value in a register,
and the write control omits the stores. Subtracting a control also includes any
difference in instruction fetch or issue.

After timing, the host checks the complete data buffer, wave results and status
padding. The read family checks every lane's K results from the final group;
the ISA check verifies the loop and waits. Repeated overwrites in one location
can be verified only by their final value. For self-contained, trace-only
collection, generate the machine-readable plan below. Like direct and suite
runs, the plan skips vector-add warmup by default. Pass `--vector-add-warmup true`
to enable it.

```sh
python3 scripts/cu_issue_plan.py >cu-issue-plan.jsonl
```

Each line gives the executable relative to the repository, exact environment
and the one timed kernel symbol. The MI300X and MI355X plan selects 891 configurations
(4,455 dispatches with five repetitions under the
[AMD clock protocol](../../docs/amd_wave_clock.md)). Pass `--full` for all 930
configurations and the four-count fits below. The usual suite runner also recognizes all three families. For
per-round comparisons, take the median over repetitions for each round count,
then fit time against the four counts for one fixed configuration. The grid
family directly reports the time of a single dispatch at each grid size.
