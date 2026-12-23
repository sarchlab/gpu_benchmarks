# L2 index probe

One active lane on gfx942 follows a ring of byte offsets. Each non-temporal
global load supplies the next address. A VMEM wait and an unsigned checksum
addition separate loads. One final two-dword store returns the last offset
and the sum modulo 2^32. The host checks both by default.

```sh
make PLATFORM=rocm all check-isa
BENCH_PARAM_base_count=17 BENCH_PARAM_pattern=xor BENCH_PARAM_layout=tile \
  rocprofv3 --kernel-trace --output-format csv -- ./l2_index_probe
```

When enabled, the vector-add warmer runs before the host uploads the ring. There
is no chase primer. Take the duration of the single `l2_index_probe` dispatch
from the kernel trace and divide by the number of steps for ns/load.
This includes compulsory accesses, loop instructions and dispatch overhead.
Keep timing and counter runs separate.

## Address design

Sweep `base_count` from 1 to 24, including both sides of 16 ways. For each
line position j, visit bases i = 0 through base_count − 1, then advance j.
Each node is the first dword at the following byte offset from an 8 MiB
virtual address boundary.

```
shift + 2048 * (128 * i + low) + 128 * j
```

| layout | j | shift (bytes) | steps |
| --- | --- | ---: | ---: |
| single | 0 | 0 | 2049 |
| tile | 0–31 | 0 | 8193 |
| tile_shifted | 0–31 | 131072 | 8193 |

| pattern | low for single | low for either tile |
| --- | --- | --- |
| modulo | 0 | 0 |
| xor | i | i rounded down to even |
| spread | 2i | 2i |

The default is one base, single, modulo. The full matrix has 216 cases.
Set `BENCH_PARAM_vector_add_warmup=true` to enable the optional warmer.

## Predictions and limits

Suppose 16 slices are interleaved every 128 B with 128 sets per slice and
16 ways per set. For q = floor(address / 2048), a modulo index uses q's low
seven bits. Folding XORs consecutive seven-bit chunks of q. With contiguous
aligned physical addresses, modulo concentrates the modulo pattern and
folding concentrates the xor pattern. The spread control distributes the
nodes under both hypotheses. Tiles touch two modeled sets on every slice
per base, testing for collisions even when individual lines move between
slices. The shifted tile changes the starting set pair.

Look for a latency increase together with more TCC misses near 17 bases.
Check per-instance TCC read distribution and confirm reads reach L2, since
the NT hint alone does not guarantee this. GPU physical pages may be
noncontiguous across 2 MiB boundaries. Translation, prefetching, slice
hashing and replacement policy can all affect the transition. Timing alone
cannot identify an exact physical index function.
