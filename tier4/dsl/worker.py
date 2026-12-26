"""Run compiled DSL plans with the selected AMD timer. No runtime compilation or autotuning."""
import argparse
import base64
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from oracle import DTYPES, host_input, verify


def load_launcher(path):
    lib = ct.CDLL(str(path.resolve()))
    ptr, size, u = ct.c_void_p, ct.c_size_t, ct.c_uint
    for fn, result, args in (
        (lib.check_device, None, []),
        (lib.allocate, ptr, [size]),
        (lib.release_buffer, None, [ptr]),
        (lib.upload, None, [ptr, ptr, size]),
        (lib.reset_buffer, None, [ptr, size]),
        (lib.download, None, [ptr, ptr, size]),
        (lib.bind_object, ptr, [ptr, ct.c_char_p, ct.POINTER(ptr)]),
        (lib.unload_object, None, [ptr]),
        (lib.start_sample, None, []),
        (lib.dispatch_kernel, None, [ptr, u, u, u, u, u, ptr, size]),
        (lib.finish_sample, None, []),
    ):
        fn.restype, fn.argtypes = result, args
    lib.check_device()
    return lib


def prepare(lib, bundle, launch, buffers):
    sha = launch["object_sha256"]
    image = (bundle / "images" / (sha + ".co")).read_bytes()
    if sha256(image).hexdigest() != sha:
        raise ValueError(f"object mismatch: {sha}")
    module = ct.c_void_p()
    fn = lib.bind_object(image, launch["kernel"].encode(), ct.byref(module))
    wg = launch["workgroup"]
    grid = [a // b for a, b in zip(launch["grid"], wg)]
    packed = bytearray(base64.b64decode(launch["args"], validate=True))
    for ptr in launch["pointers"]:
        address = buffers[ptr["buffer"]] + ptr["addend"]
        struct.pack_into("<Q", packed, ptr["offset"], address)
    return module, (fn, *grid, wg[0], launch["dynamic_lds"], bytes(packed), len(packed))


def execute(lib, bundle, case, repeats, log):
    addresses, reset, outputs = {}, [], []
    for spec in case["buffers"]:
        dtype = DTYPES[spec["dtype"]]
        nbytes = spec["elements"] * np.dtype(dtype).itemsize
        address = lib.allocate(nbytes)
        addresses[spec["name"]] = address
        if spec["role"] == "input":
            src = host_input(spec)
            lib.upload(address, src.ctypes.data, src.nbytes)
            del src
        else:
            reset.append((address, nbytes))
            if spec["role"] == "output":
                outputs.append((spec, address, np.empty(spec["elements"], dtype=dtype)))
    tasks = [prepare(lib, bundle, task, addresses) for task in case["launches"]]
    for rep in range(1, repeats + 1):
        for address, size in reset:
            lib.reset_buffer(address, size)
        lib.start_sample()
        for _, args in tasks:
            lib.dispatch_kernel(*args)
        lib.finish_sample()
        for spec, address, output in outputs:
            lib.download(output.ctypes.data, address, output.nbytes)
            verify(spec, output)
        print(json.dumps(dict(id=case["id"], repetition=rep, verified=True)), file=log, flush=True)
    for module, _ in tasks:
        lib.unload_object(module)
    for address in addresses.values():
        lib.release_buffer(address)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("repeats", type=int)
    parser.add_argument("ids", type=int, nargs="+")
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    launcher = load_launcher(args.library)
    with args.log.open("w") as output:
        for ident in args.ids:
            plan = json.loads((args.bundle / "catalog" / f"{ident}.json").read_text())
            execute(launcher, args.bundle, plan, args.repeats, output)
