# Instruction sequence (gfx942)

Measure the slope of kernel duration versus iterations separately at each
gap, wave count, pair and dependency. Subtract the independent slope from
the dependent slope to estimate exposed delay. Each iteration includes a
checksum, loop control, any filler and, for memory, a wait for the result.
The difference need not equal the producer's latency.

Run from the repository root on MI300X:

```sh
make -C tier1/instruction_sequence/hip PLATFORM=rocm all check-isa
python3 scripts/collect_rocm.py --gpu 0 --tier 1 --benchmark instruction_sequence --cpu-verify on --reps 7 --output iseq-results
```

The MI300X command selects 837 configurations. Add `--full` for all 1,152
dependency_chain configurations in the manifest. Each launches one
workgroup of 1, 4 or 16 wave64s with 1,024, 4,096 or 16,384 iterations. The
producer and consumer are separated by 0, 1, 2, 3, 4, 8, 16 or 64 independent
v_add_u32 instructions (v_lshlrev_b32 for valu_valu). These read constants
and rotate through 16 scratch destinations. Paired loop heads have the same
offset and alignment, opcodes and widths. Independent consumers use a ready
register containing the same value, except for the implicit branch operands.

| Pair | Producer | Consumer | Checksum increment |
|---|---|---|---:|
| valu_valu | v_add_u32 | v_xor_b32 | 7 |
| valu_salu | v_cmp_lt_i32 | s_and_b64 | 1 |
| valu_branch | v_cmp_lt_i32 | s_cbranch_vccz | 1 |
| salu_valu | s_add_u32 | v_xor_b32 | 1 |
| salu_branch | s_mov_b64 | s_cbranch_execz | 1 |
| valu_vmem | v_lshlrev_b32 | global_load_dword | -1 |
| valu_lds | v_lshlrev_b32 | ds_read_b32 | 7 |
| firstlane | v_readfirstlane_b32 | s_add_u32 | 4 |

The two branches read VCC or EXEC implicitly. Both masks start full, and
the producer writes a full mask to the tested register or a scratch pair.
An unexpected taken branch skips a checksum increment. The contrast includes
the special-register write itself and, for EXEC, implicit reads by vector
instructions. VMEM reads the low word of each thread's own all-ones output
sentinel. Its vmcnt(0) wait serializes iterations and may dominate the
measured slope, hiding a small address dependency. LDS reads its own initialized word within 4 KiB of shared memory.
Verification checks the accumulated sum modulo 2^32 and a zero upper word.

For individual runs use BENCH_PARAM_ followed by the parameter name. Setting
BENCH_PARAM_pattern to loop_control or loop_layout delegates to loop_wait
using its parameters (entry_offset_N for loop_layout, default entry_offset_0,
v_add_u32, two ops). The original commands and calibration series retain
ownership of those cases. instruction_cost remains a separate benchmark.

The two aliases are direct invocations for reproducing an existing case
with the same launch and verification code. They emit the original lw_*
symbol and the selected pattern in the parameters. They are intentionally
outside the instruction_sequence manifest, which schedules dependency_chain
only. Use the [loop_wait manifest](../../loop_wait/hip/params.json) and its
layout schedule for automated collection of these cases.

```sh
BENCH_PARAM_pattern=loop_control BENCH_PARAM_layout=head_offset_8 tier1/instruction_sequence/hip/instruction_sequence
BENCH_PARAM_pattern=loop_layout BENCH_PARAM_layout=entry_offset_64 tier1/instruction_sequence/hip/instruction_sequence
```
