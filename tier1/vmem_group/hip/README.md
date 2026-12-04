# Grouped vector memory instructions on gfx942

A single 64-lane wave issues **K** consecutive temporal `global_load_dword` or
`global_store_dword` instructions and executes `s_waitcnt vmcnt(0)` after each
group. The scaling parameter **N** counts groups. With K=64 and N=64, the
measured loop executes 4,096 vector memory instructions and 64 waits. K measures
the distance between explicit waits; actual concurrency also depends on hardware
backpressure, instruction issue and completion.

Each lane accesses a separate 128-byte line, one dword per line. In
`repeated` mode all instructions use the same 64 lines (8 KiB footprint). In
`rotating` mode instruction i visits set i modulo 64, across group boundaries
(512 KiB footprint). Thus with K=64 the wave uses 64 disjoint sets between
waits. Compare the trend within each mode when studying overlap: the two modes
also differ in working-set size and locality.

* Operations: load and store, with separate kernels for each K.
* K: every integer from 1 through 16, then 32 and 64.
* N: 64, 128, 256, 512. The full sweep has 288 configurations.
* Default: seven independent executions per configuration. Set `--reps` to change this.

Build from the repository root on a ROCm system:

```sh
make -C tier1/vmem_group/hip PLATFORM=rocm all check-isa
go build -o gpubench ./cmd/gpubench
./gpubench run --platform rocm --benchmark vmem_group --vector-add-warmup=false --db results.db
python3 scripts/analyze_vmem_group.py results.db --session 1 --out-dir group-results --plot
```

Use the session ID of the collection. The analysis takes the median kernel
time for each N and fits `time_ns = intercept_ns + N * ns_per_group`. The two
plots show K on the x-axis and **ns/group** on the y-axis; each has a curve per
address mode. `fits.csv` includes the four-point slope, intercept, and separate
slopes over 64–128, 128–256 and 256–512 groups. `timings.csv` gives the min,
median and max across repetitions for each point. Compare the three interval
slopes against the run-to-run spread before interpreting a single slope as
steady-state latency. The slope includes the group wait and loop control.
Omit `--plot` for standard-library-only CSV output.

Each dispatch includes operand setup and loop control. Stores update their
test value once per group. Loads use distinct destination VGPRs within a
group and export the final group's K values once per lane after the loop.
For a fixed K, setup and the readback epilogue have fixed instruction counts.
There is no in-kernel primer. The harness's optional vector-add clock warmer
uses separate buffers and is disabled by the collection command above.
Input initialization and CPU validation occur outside the timed dispatch. These choices do not imply a particular initial cache state.

The kernels precompute all 64 lane offsets before entering the loop. Each
assembly loop encodes the register choices for one ring period, consisting
of `64 / gcd(K,64)` groups. For example, a rotating K=3 group starting at
set 63 uses sets 63, 0 and 1 before its single wait. Each group executes
the same countdown and conditional branch. Static instruction footprint
varies with K. K=15 has 64 phases, totaling 960 VMEM instructions before
the code repeats; its compiled store loop occupies 9,212 bytes. Consider instruction-fetch behavior as well as memory
issue and completion when interpreting differences between group widths.

The executable verifies all returned load values or the entire store allocation,
including untouched padding. Overwrites of the same dword are observable only
through the final group that wrote it. The ISA check inspects all 36 compiled
kernel loops to verify the K instructions, operands and group waits.
