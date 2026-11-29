# Vector cache latency on gfx942

One lane follows a shuffled cycle of nodes in GPU memory. Each node holds the **byte offset** of its successor from the start of the allocation. The loop uses that value directly as the offset of its next load. The node permutation uses the same seed, generator and shuffle as the [original HIP benchmark](https://github.com/sarchlab/gpu_benchmarks/blob/8355c041dec89b82876fbac3fe52a1304f3393a5/tier1/cache_latency/hip/cache_latency.hip). This variant has its own benchmark name, kernel name and results.

## Build and inspect

```sh
make PLATFORM=rocm check-isa
./cache_latency_vector 4096
```

The build targets gfx942 explicitly. The ISA check extracts the gfx942 code object from the linked executable and disassembles it. CI uses ROCm 10.2.0, cross-builds both the original HIP benchmark and this variant, and prints their linked gfx942 instructions alongside the compiler version. The vector loop below illustrates the expected instruction sequence. Register allocation can vary.

```asm
global_load_dword v1, v1, s[4:5]
s_waitcnt vmcnt(0)
s_sub_u32 s2, s2, 1
s_cmp_lg_u32 s2, 0
s_cbranch_scc1 loop
```

The load has SC1, SC0 and NT clear, enabling temporal vector L1 caching on CDNA3. Load policy permits L1 hits. Cache capacity, mapping and dispatch placement determine the observed hit rate. [AMD CDNA3 ISA, §9.1.10.2, Table 48](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf)

## Workload and timing

`BENCH_PARAM_array_bytes` (default 2 MiB) overrides the positional allocation size. `BENCH_PARAM_cacheline_bytes` (default 64) sets node spacing. Both sizes must be multiples of four. At least two nodes must fit, and byte offsets support allocations up to 4 GiB. The chain uses the first `floor(array_bytes / cacheline_bytes)` complete node slots. `BENCH_PARAM_rng_seed` defaults to 42.

The optional vector-add warmer precedes the primer. Setting `BENCH_PARAM_vector_add_warmup=false` skips only the warmer. The first `vector_pointer_chase_kernel` launch primes up to one lap, capped at 256 MiB of node spacing, with a minimum of one load. The second launch starts at the same node and is timed using HIP events. Both launch one block of one thread. The host checks the two terminal byte offsets against the CPU permutation before emitting one kernel record and the summary. Replay both launches and charge only the second.

`BENCH_PARAM_measure_laps` defaults to four. The timed access count is laps times nodes, clamped to [131072, 16000000], plus one when the result is a whole number of laps. This makes the expected timed endpoint distinct from the start. `BENCH_PARAM_num_accesses` overrides this calculation with an exact positive uint32 count. Derive ns/access as `time_ms * 1e6 / num_accesses`; the time includes dispatch and loop control. Large footprints can receive only a partial primer or timed traversal.

## Hardware qualification

The cross-build establishes the executable's instructions. MI300X dispatch verification, cache-path qualification and a separate measured baseline are pending under [#207](https://github.com/sarchlab/gpu_benchmarks/issues/207). When collecting, run the ISA check on the actual hardware build, record the compiler, device and clocks, and identify the second chase dispatch in the trace. Collect target-supported vector L1 request/hit counters for that dispatch across footprints before interpreting a latency as an L1 hit measurement.
