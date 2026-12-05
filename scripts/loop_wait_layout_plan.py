#!/usr/bin/env python3
"""Emit one dispatch configuration per line for the MI300X loop-head layout sweep."""
import itertools
import json


def cases():
    """Measure each loop-head offset at both workgroup sizes."""
    for offset, threads, iterations in itertools.product(
        range(0, 257, 4), (64, 1024), (64, 128, 256, 512)
    ):
        params = {
            "layout": f"entry_offset_{offset}",
            "instruction": "v_add_u32",
            "ops_per_iter": 2,
            "iterations": iterations,
            "num_blocks": 1,
            "threads_per_block": threads,
            "vector_add_warmup": "false",
        }
        yield {
            "benchmark": "loop_wait",
            "executable": "tier1/loop_wait/hip/loop_wait",
            "symbol": f"lw_entry_offset_{offset}_v_add_u32_k2",
            "params": params,
            "env": {f"BENCH_PARAM_{key}": str(value) for key, value in params.items()},
        }


if __name__ == "__main__":
    for case in cases():
        print(json.dumps(case, separators=(",", ":")))
