# Pointer chasing after a host overwrite

One active lane follows a randomized 80 MiB ring with one 32-bit successor byte offset per aligned 128-byte node. Every address depends on the preceding load. The two measured dispatches use the same five-instruction loop as [the ordinary vector chase](../../pointer_chasing_vector/hip/README.md).

1. Generate one cycle over 655,360 nodes using the ordinary shuffle (MT19937, seed 42). Upload a compact successor table and initialize two result slots.
2. Run the suite vector-add clock warmer. A GPU kernel writes all 128 bytes of every node of A from the compact table. In the `swept` arm it also fills a separate 768 MiB region. The sweep applies cache pressure; residency is an experimental outcome.
3. Synchronize and copy the full ring from pinned host memory to A (`same`) or a disjoint allocation B (`other`). A holds identical bytes in the two arms so both probes follow the same physical offsets. This same-value overwrite controls address dependencies but does not check stale-value coherence.
4. Enqueue two one-lane probes consecutively in the same stream, with the same starting node and traversal length. The first probe establishes the history for the second. After both finish, verify each terminal offset against the host permutation.

The four lengths visit 65,536, 163,840, 327,680 or 655,360 distinct nodes (8, 20, 40 or 80 MiB counting 128 bytes per visited node). Each probe loads one dword per step. The full-ring endpoint equals its starting offset.

Build with `make PLATFORM=rocm check-isa`. For example:

```sh
BENCH_PARAM_initial_state=swept BENCH_PARAM_copy_target=other \
BENCH_PARAM_num_accesses=163840 BENCH_PARAM_vector_add_warmup=true \
rocprofv3 --kernel-trace --output-format csv -- ./pointer_chasing_vector_overwrite
```

Use the two `vector_pointer_chase_kernel` dispatches in submission order. Both are measured. Fit their trace durations separately against traversal length in each arm, reporting ns per dependent step. The suite stdout timer covers the pair. Ordinary vector-chase measurements use a 64-byte node and an untimed primer, so compare them as separate reference measurements.
