"""Bind explicit and hidden HSA arguments. No host or GPU addresses are serialized."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import selection
from graph import Ptr, buffers, calls


def check_arch(record, kind):
    # v1.4 artifacts were generated exclusively for gfx942.
    if record.get("arch", "gfx942") != amd.target():
        raise ValueError(f"{kind} architecture does not match {amd.target()}")


def read_weights(path):
    info = json.loads(path.with_suffix(".json").read_text())
    check_arch(info, "weight pack")
    return info


def check_inputs(bundle, plan):
    check_arch(plan, "generation plan")
    weights, = (b for b in plan["buffers"] if b["name"] == "weights")
    info = read_weights(bundle/weights["file"])
    if any(info[k] != weights[k] for k in ("bytes", "sha256")):
        raise ValueError("weight sidecar does not match generation plan")


def bind(call, op):
    meta = op["metadata"]
    args = bytearray(meta[".kernarg_segment_size"])
    pointers = []
    abi = meta[".args"]
    public = [a for a in abi if not a[".value_kind"].startswith("hidden_")]
    extra = public[len(call.args):]
    if (len(public) < len(call.args) or len(extra) > 2 or
            any(a[".value_kind"] != "global_buffer" or a[".size"] != 8 for a in extra)):
        raise ValueError(f"unexpected scratch or missing argument {call.fn}")
    for a, x in zip(public, call.args):
        off, size, kind = a[".offset"], a[".size"], a[".value_kind"]
        if isinstance(x, Ptr) or x is None:
            if size != 8 or kind != "global_buffer":
                raise ValueError(f"invalid pointer slot {a}")
            if x is not None:
                pointers.append(dict(offset=off, buffer=x.name, addend=x.offset))
        else:
            if size != 4 or kind != "by_value":
                raise ValueError(f"invalid scalar slot {a}")
            struct.pack_into("<f" if isinstance(x, float) else "<i", args, off, x)
    wg = list(call.block)
    dims = 3 if call.grid[2] > 1 else 2 if call.grid[1] > 1 or wg[1] > 1 else 1
    fields = {"hidden_grid_dims": dims}
    for i, axis in enumerate("xyz"):
        fields["hidden_block_count_"+axis] = call.grid[i]
        fields["hidden_group_size_"+axis] = wg[i]
    for a in abi[len(public):]:
        if a[".value_kind"] in fields:
            off, n = a[".offset"], a[".size"]
            args[off:off+n] = fields[a[".value_kind"]].to_bytes(n, "little")
    return dict(kernel=meta[".name"], trace=op["trace"], object_sha256=op["object_sha256"],
                grid=[x*y for x, y in zip(call.grid, wg)], workgroup=wg,
                dynamic_lds=op["dynamic_lds"], args=base64.b64encode(args).decode(), pointers=pointers)


def bind_lt(call, op, sizes):
    names = dict(zip(("x", "w", "out"), call.args))
    result = dict(op)
    result["pointers"] = []
    for p in op["pointers"]:
        name = p["buffer"]
        if name in names:
            x = names[name]
            ptr = dict(p, buffer=x.name, addend=p["addend"]+x.offset)
        else:
            sizes[name] = max(sizes.get(name, 0), p["addend"] + p["bytes"])
            ptr = {k: p[k] for k in ("offset", "buffer", "addend")}
        result["pointers"].append(ptr)
    return result


def plan(bundle, case, revision, operators, lt):
    weights = f"inputs/{case['model_size']}.{case['precision']}.bin"
    info = read_weights(bundle/weights)
    prompt = f"inputs/prompt.{case['vocab']}.{case['batch']}.{case['context']}.bin"
    inputs = [dict(name="weights", file=weights, bytes=info["bytes"], sha256=info["sha256"]),
              dict(name="prompt", file=prompt, bytes=4*case["batch"]*case["context"],
                   sha256=sha256((bundle/prompt).read_bytes()).hexdigest())]
    launches, sizes = [], {}
    for call in calls(case, info["offsets"]):
        key = call.signature()
        if call.fn == "lt":
            op = bind_lt(call, lt[key], sizes)
        else:
            op = bind(call, operators[key])
        launches.append(dict(op, op=call.op, step=call.step, layer=call.layer))
    scratch = [dict(name=k, bytes=n, zero=True) for k, n in sizes.items()]
    return dict(case, arch=amd.target(), revision=revision, buffers=inputs+buffers(case)+scratch, launches=launches)


def generate(bundle, selected, revision):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected full GPU Benchmarks git revision")
    check_arch(json.loads((bundle/"versions.json").read_text()), "operators")
    operators = json.loads((bundle/"operators.json").read_text())
    solutions = bundle/"lt.json"
    lt = json.loads(solutions.read_text()) if solutions.exists() else {}
    folder = bundle/"plans"
    folder.mkdir(exist_ok=True)
    for case in selected:
        record = plan(bundle, case, revision, operators, lt)
        path = folder/f"{case['id']}.json"
        path.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")))
        print(path, len(record["launches"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--ids", nargs="+", type=int)
    args = ap.parse_args()
    generate(args.bundle, selection(args.ids), args.revision)
