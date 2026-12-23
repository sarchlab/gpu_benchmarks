# Natural workgroup placement on MI300X

Run `./gpubench run --benchmark natural_workgroup_placement --reps 7` from the
repository root on gfx942. The manifest covers 18 cases, with 64 through
1,728 workgroups, each containing 8 × 8 × 8 threads. Every process launches
the target once on the default stream. Pass `--vector-add-warmup true` to
enable the optional clock warmer. Leave both CU mask environment variables unset.

Local thread (0,0,0) reads its wave's full HW_REG_HW_ID and HW_REG_XCC_ID.
Each kernel result contains a `params.records` array of
`[x, y, z, hw_id, xcc_id]` rows, in x-fastest workgroup order. Coordinates
identify a workgroup within a dispatch. Row order gives no execution order,
and individual waves other than the leader's are unobserved.

For one sample, build with `make PLATFORM=rocm` in this directory and run
`BENCH_PARAM_n=7 BENCH_PARAM_shape=cubic ./natural_workgroup_placement`.
Use `make PLATFORM=rocm natural_workgroup_placement.hsaco` to produce a
standalone code object with the same kernel entry point, which takes a
single pointer to pairs of unsigned 32-bit integers (hardware ID first).
