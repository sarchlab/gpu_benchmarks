#!/usr/bin/env python3
"""Emit one dispatch configuration per line for the MI300X loop-head layout sweep."""
import itertools
import json


def cases():
    """Pair the aligned reference and four shifted heads at each launch shape."""
    for offset, threads, iterations in itertools.product(
        (0, 8, 20, 28, 52), (64, 1024), (64, 128, 256, 512)
    ):
        params = {
            "instruction": "v_add_u32",
            "ops_per_iter": 2,
            "iterations": iterations,
            "num_blocks": 1,
            "threads_per_block": threads,
            "vector_add_warmup": "false",
        }
        if offset == 0:
            benchmark = "instruction_cost"
            params["dependency"] = "chained"
            symbol = "ic_v_add_u32_chained_k2"
        else:
            benchmark = "loop_wait"
            layout = f"head_offset_{offset}"
            params["layout"] = layout
            symbol = f"lw_{layout}_v_add_u32_k2"
        yield {
            "benchmark": benchmark,
            "executable": f"tier1/{benchmark}/hip/{benchmark}",
            "symbol": symbol,
            "params": params,
            "env": {f"BENCH_PARAM_{key}": str(value) for key, value in params.items()},
        }


if __name__ == "__main__":
    for case in cases():
        print(json.dumps(case, separators=(",", ":")))
