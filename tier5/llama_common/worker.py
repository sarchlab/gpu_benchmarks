"""Prepare one native HIP sequence and check every output after each repetition."""
import argparse
import base64
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import struct

import ml_dtypes
import numpy as np

from cases import selection
from graph import buffers, calls
from plan import check_inputs


def library(path):
    lib = ct.CDLL(str(path))
    ptr, size, u32 = ct.c_void_p, ct.c_size_t, ct.c_uint
    for fn, result, args in (
        (lib.create_sequence, ptr, []),
        (lib.new_buffer, ptr, [ptr, size, ptr, ct.c_int]),
        (lib.load_module, ptr, [ptr, ptr]),
        (lib.add_launch, None, [ptr, ptr, ct.c_char_p, *([u32]*7), ptr, size]),
        (lib.generate, None, [ptr]),
        (lib.download, None, [ptr, ptr, size]),
        (lib.destroy_sequence, None, [ptr]),
    ):
        fn.argtypes, fn.restype = args, result
    return lib


def read_plan(bundle, case):
    plan = json.loads((bundle/"plans"/f"{case['id']}.json").read_text())
    check_inputs(bundle, plan)
    if not case.items() <= plan.items() or not plan["launches"]:
        raise ValueError("invalid case key or empty sequence")
    declared = [(op["step"], op["layer"], op["op"]) for op in plan["launches"]]
    if declared != [(c.step, c.layer, c.op) for c in calls(case)]:
        raise ValueError("plan does not match the generation sequence")
    sizes = {b["name"]: b["bytes"] for b in plan["buffers"]}
    if (any(sizes.get(b["name"]) != b["bytes"] for b in buffers(case)) or
            sizes.get("prompt") != 4*case["batch"]*case["context"]):
        raise ValueError("wrong allocation size")
    return plan


def init(lib, seq, bundle, plan):
    buffers, modules = {}, {}
    for item in plan["buffers"]:
        name, n = item["name"], item["bytes"]
        data = None
        if "file" in item:
            data = np.memmap(bundle/item["file"], dtype=np.uint8, mode="r")
            if data.nbytes != n or sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"invalid input {name}")
        if name in buffers or n <= 0:
            raise ValueError(f"invalid buffer {name}")
        ptr = lib.new_buffer(seq, n, None if data is None else data.ctypes.data, item.get("zero", False))
        buffers[name] = ptr, n
    for op in plan["launches"]:
        key = op["object_sha256"]
        if key not in modules:
            data = (bundle/"images"/(key+".co")).read_bytes()
            if sha256(data).hexdigest() != key:
                raise ValueError(f"wrong executable {key}")
            modules[key] = lib.load_module(seq, data)
        args = bytearray(base64.b64decode(op["args"], validate=True))
        for p in op["pointers"]:
            base, size = buffers[p["buffer"]]
            off = p["offset"]
            if not 0 <= p["addend"] < size or off < 0 or args[off:off+8] != bytes(8):
                raise ValueError("invalid argument pointer")
            struct.pack_into("<Q", args, off, base+p["addend"])
        dims = op["grid"] + op["workgroup"]
        if len(dims) != 6 or min(dims) < 1 or any(x % y for x, y in zip(dims, dims[3:])):
            raise ValueError("invalid grid")
        lib.add_launch(seq, modules[key], op["kernel"].encode(), *dims,
                       op["dynamic_lds"], bytes(args), len(args))
    return buffers


def verify(logits, tokens):
    scores = logits.astype(np.float32)
    if (not np.isfinite(scores).all() or np.any(np.ptp(scores, axis=1) == 0) or
            not np.array_equal(scores.argmax(axis=1), tokens)):
        raise ValueError("nonfinite, degenerate logits or incorrect GPU greedy decisions")
    return dict(tokens=tokens.tolist(), maxima=scores.max(axis=1).tolist())


def run(lib, bundle, case, repeats, log):
    plan = read_plan(bundle, case)
    seq = lib.create_sequence()
    try:
        buffers = init(lib, seq, bundle, plan)
        n = plan["generated"]*plan["batch"]
        tokens = np.empty(n, dtype="<i4")
        dtype = np.float16 if plan["precision"] == "fp16" else ml_dtypes.bfloat16
        logits = np.empty((n, plan["vocab"]), dtype=dtype)
        for rep in range(1, repeats+1):
            lib.generate(seq)
            for name, array in (("tokens", tokens), ("logits", logits)):
                ptr, size = buffers[name]
                if size != array.nbytes:
                    raise ValueError(f"unexpected {name} size")
                lib.download(array.ctypes.data, ptr, size)
            result = verify(logits, tokens)
            print(json.dumps(dict(id=case["id"], repetition=rep, verified=True,
                                  **result)), file=log, flush=True)
    finally:
        lib.destroy_sequence(seq)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("library", type=Path)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("log", type=Path)
    ap.add_argument("repeats", type=int)
    ap.add_argument("ids", nargs="+", type=int)
    args = ap.parse_args()
    native = library(args.library)
    with args.log.open("w") as log:
        for case in selection(args.ids):
            run(native, args.bundle, case, args.repeats, log)
