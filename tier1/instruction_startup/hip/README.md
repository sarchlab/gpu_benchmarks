# Instruction startup

Run the same one-wave, one-instruction gfx942 target after a matched empty
conditioner. All three entry symbols consist of `s_endpgm` with zero kernel
arguments. When enabled, the vector-add clock warmer completes before the conditioner.
The conditioner and target are queued in order on one HIP stream without a
timing event or host synchronization between them.

| `conditioner` | Entry relative to the target |
|---|---|
| `same_pc` | The target itself |
| `same_region` | +2 KiB, a different line in the same aligned 4 KiB region |
| `different_region` | +2 MiB, a different virtual region |

These are code positions. Mapping granularity, instruction cache and address
translation residency must be established separately. The link checks cover
the offsets and contents of the three entry points.

```sh
make PLATFORM=rocm all check-isa
AMD_OPT_FLUSH=1 BENCH_PARAM_conditioner=same_pc \
  rocprofv3 --kernel-trace -f csv -d timing --output-file trace -- ./instruction_startup
```

The standard sweep uses one workgroup of 64 threads per dispatch. Use the
second instruction-startup device dispatch for timing, even when both
dispatches have the same name. Match the conditioner and target by launch
order, queue and geometry, and use the target's kernel trace timestamps.
The `instruction_startup_pair` result describes the GPU event bracket
around both launches. It is a host-side aggregate label and does not appear
in the kernel trace. Record Agent acquire and release, and audit the AQL
barrier bit for the baseline runtime when measuring an unfamiliar setup.

For a separate placement and first-issue diagnostic:

```sh
AMD_OPT_FLUSH=1 BENCH_PARAM_conditioner=same_pc \
  rocprofv3 --att --kernel-trace -f csv --att-target-cu 0 \
  --att-shader-engine-mask 0xffffffff --kernel-iteration-range 1-2 \
  --kernel-include-regex '(^|::)instruction_startup_(target|same_region|different_region)(\(|$)' \
  -d first-issue --output-file trace -- ./instruction_startup --conditioner-workgroups 608
python3 ../../../scripts/analyze_instruction_startup.py first-issue same_pc --conditioner-workgroups 608
```

Run each conditioner with the same geometry. The optional workgroup count
applies to the conditioner only and increases placement coverage. The
decoder records the target shader engine and CU, the cycles from dispatch
marker to wave start, and the cycles from wave start to first issue.
The placement-qualified comparison requires an observed conditioning wave
end on the target CU. When the ATT realtime clock permits it, the decoder
also reports whether the earliest observed conditioning wave end on that CU
precedes target wave start. This orders two observed waves. Completion of
the entire conditioner dispatch requires separate evidence. Keep missing
coverage or uncertain ordering visible in the results. ATT can alter
scheduling and cache state.
Use counter-free, ATT-free kernel traces as the timing baseline and use
separate instruction-cache counter passes to corroborate residency.
