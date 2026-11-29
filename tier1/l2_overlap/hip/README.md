# L2 overlap under mixed-access contention (gfx942)

Compare the time to issue and retire a batch of vector memory requests with a write on the same line as two reads (`conflict`) or on an adjacent line (`control`). Each K uses one kernel symbol for both modes. Only the store displacement changes within a pair. The workload targets the MI300X L2. Hardware timings and cache-hit measurements are pending.

## Access pattern

Four workgroups each launch one 64-lane wave. Only lane zero issues memory operations, so coalescing across lanes cannot combine independent addresses. Each workgroup owns its region. Its 128-byte-aligned hot base is A. A round issues the following sequence:

1. Read a dword at A.
2. Read the first floor(K/2) independent dwords.
3. Store the round number at A+8 (conflict) or A+136 (control).
4. Read the remaining independent dwords, then the hot dword at A+4.
5. Wait once for the vector batch, then add all K+2 load results to the checksum.

Independent read i uses A+256+i×stride bytes. Compact mapping starts A at the start of its region and uses stride 128. Shifted mapping adds 896 bytes and uses stride 384. The allocation and all read addresses match within a pair. Distinct words avoid read/write data races. Each wave performs 1,021 rounds, issuing 4×(K+3) useful bytes per round plus one final checksum store per wave per launch. Timings include address arithmetic, checksum reduction, loop control and the final store. Increasing K changes each of these costs. Compare conflict/control at the same K and mapping. K counts issued independent load instructions per round. At K=64 the ISA places 67 vector memory operations before the explicit wait. Hardware queues can throttle issue before that wait, so the number simultaneously outstanding requires separate measurement.

## Cache entry and replay

The optional vector-add clock warmer precedes a mandatory untimed primer that reads both candidate hot lines and every independent line. The timer brackets one specialized kernel launch. For replay, execute `l2_overlap_prime` with the same initialized data and geometry, preserve cache state, then time only `l2_overlap_k<K>`. The host verifies each wave's sum and every allocated word, including both candidate store addresses, before it emits the timing record.

The primer and measured payload accesses use gfx942 vector dword instructions with SC1=0, SC0=0, NT=1. AMD specifies a CU cache miss/evict policy, an L2 hit/stream policy and a last-level hit/evict policy for these controls. The address layout and primer target L2 hits. Workgroup placement across XCDs, replacement and concurrent activity can affect actual residency. Qualify L2 hits and clocks on the measurement device. [AMD Instinct MI300 ISA, section 9.1.10.2, Tables 48–49](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf)

## Build, collect and compare

From the repository root:

```sh
./gpubench compile --benchmark l2_overlap --platform rocm
./gpubench run --benchmark l2_overlap --platform rocm --reps 7 --db l2-overlap.db
```

Record the applied clock and partition mode with the measurement session. Archive the per-repetition data to quantify dispersion. This query exports both curves and their raw samples across all K-specialized symbols; keep sessions, warm-up policies and mappings separate:

```sh
sqlite3 -header -csv l2-overlap.db > samples.csv <<'SQL'
SELECT r.session_id, json_extract(s.params_json, '$.vector_add_warmup') AS warmer,
       json_extract(s.params_json, '$.mapping') AS mapping,
       json_extract(s.params_json, '$.mode') AS mode,
       CAST(r.scaling_param_value AS INT) AS k, r.repetition, s.time_ms
FROM runs AS r JOIN kernel_results AS s ON s.run_id = r.id
WHERE r.benchmark = 'l2_overlap' AND r.status = 'ok'
ORDER BY r.session_id, warmer, mapping, mode, k, r.repetition;
SQL
```

For example, plot the median and range across repetitions in each (session, warmer, mapping, mode, K) group. The executable also emits raw event and host time, geometry, base/stride/store displacements, round count and cache entry controls as JSON lines.

## Cross-build verification

Run `bash tests/l2_overlap_gfx942.sh` on a Linux ROCm development system, or inside `rocm/dev-ubuntu-24.04:10.2.0-full`. The check exercises layout and checksum error detection on the CPU, builds the executable, extracts its embedded gfx942 image and checks the issued requests and waits for every K. It requires no GPU.
