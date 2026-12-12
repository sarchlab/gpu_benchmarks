"""Vary the code-region footprint without changing the dependent work."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "instruction_pointer_chase" / "hip"))
from generate_kernels import NODE_BYTES, assemble_kernels, chase_kernel

NODES = 64
REGION_BYTES = NODES * NODE_BYTES


def node_offsets(regions, spacing):
    if not 1 <= regions <= NODES or spacing < REGION_BYTES or spacing % REGION_BYTES:
        raise ValueError("invalid number or spacing of instruction regions")

    # The entry and restart sit before the first node region. Node i always
    # keeps offset i * 64 inside its region, even as the region changes.
    return [REGION_BYTES + (i % regions) * spacing + i * NODE_BYTES for i in range(NODES)]


def variant(regions, spacing):
    return chase_kernel(
        NODES, "shuffled", symbol=f"instruction_page_chase_{regions}_{spacing}",
        offsets=node_offsets(regions, spacing),
    )


def limits_header(values):
    arrays = (
        f"constexpr unsigned {name}[] = {{{', '.join(map(str, choices))}}};\n"
        for name, choices in values.items()
    )
    return (
        "// Generated from params.json.\n#pragma once\n"
        f"constexpr unsigned node_count = {NODES};\n" + "".join(arrays)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--header", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    params = {param["name"]: param["values"] for param in manifest["non_scaling_params"]}
    regions = manifest["scaling_param"]["values"]
    spacings = params["region_spacing_bytes"]
    if args.header:
        result = limits_header({
            "valid_regions": regions, "valid_spacings": spacings, "valid_passes": params["passes"],
        })
    else:
        result = assemble_kernels(variant(n, s) for s in spacings for n in regions)
    args.output.write_text(result)


if __name__ == "__main__":
    main()
