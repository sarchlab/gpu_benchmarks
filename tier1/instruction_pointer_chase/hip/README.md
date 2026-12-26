# Instruction pointer chase

This ROCm-only gfx942 and gfx950 benchmark measures exposed instruction fetch and
indirect-branch cost in a single wave. It launches one 64-thread workgroup.
Each 64-byte-aligned node increments a scalar counter, constructs the next
PC from a code-relative immediate and jumps with s_setpc_b64. All successors live
in instruction operands. Each jump skips the alignment padding. A separate
loop gate controls the traversal count. One lane writes the total
number of visited nodes after the final traversal.

| Parameter | Meaning |
|---|---|
| target_blocks | Number of distinct nodes. The 16 declared values span 1–256 KiB, with extra points around the nominal 64 KiB L1I capacity. |
| target_order | Sequential or a reproducible shuffled traversal. Both start at node zero and visit every node. At a fixed size the nodes have the same relative positions and instruction encodings apart from successor immediates. Separate kernel symbols have different absolute PCs, aligned to the same 8 KiB boundary. |
| passes | 1, 2, 4, or 8 full passes through the same nodes in one dispatch. |
| vector_add_warmup | Standard clock warmer, disabled by default. |

The recorded code_span_bytes is the node address span (64 times target_blocks),
excluding the common entry and exit code. To estimate steady traversal cost,
fit duration against target_blocks times passes at fixed footprint and order.
This gives ns per additional hop including branch execution and amortized
loop-gate work. The first pass can have different cache state. Use the
companion [startup benchmark](../../instruction_startup/hip/README.md) for
first-instruction latency and [page chase](../../instruction_page_chase/hip/README.md)
to vary the virtual-region footprint at fixed work.

~~~sh
make PLATFORM=rocm all check-isa
BENCH_PARAM_target_blocks=1024 BENCH_PARAM_target_order=shuffled BENCH_PARAM_passes=4 \
  rocprofv3 --kernel-trace -f csv -d trace -- ./instruction_pointer_chase
~~~

The example above is a legacy profiler check. For
[AMD calibration](../../../docs/amd_wave_clock.md) use the clocked target
duration across five independent repetitions.

For the profiler check, use the matching kernel's End_Timestamp minus
Start_Timestamp from the counter-free kernel trace. The executable
also emits the standard suite result for protocol validation. Use separate
passes for ATT and counters. SQC_ICACHE_MISSES and SQC_TC_INST_REQ support
interpreting the cache transition. Code span, prefetch, address translation,
and lower-cache service all can contribute.

## Exact-entry first-issue diagnostic

The optional diagnostic queues three launches on the default stream. First
it runs a one-instruction instruction_fetch_probe to prime the PC, then
runs one of two separate conditioning entries, then repeats the exact same
probe. Both conditioning entries branch to an exit within the probe's
4 KiB code region and outside its line. The control starts with s_nop.
The other starts with s_icache_inv. There is no HIP event or host
synchronization between these three launches.

~~~sh
./instruction_pointer_chase --first-issue control
./instruction_pointer_chase --first-issue invalidate
~~~

For the first-issue comparison, capture ATT in a separate invocation for
each condition. The second instruction_fetch_probe dispatch is the target.
Verify from the captured waves that prime, conditioner, and target use the
same instruction-cache instance before interpreting a difference. If queue
masking is used, confirm actual placement from the trace. The diagnostic is
outside the declared chase sweep and uses the captured trace for timing. Check the
control's residency with an independent instruction-cache counter pass,
since dispatch acquire may invalidate previously fetched instructions.
