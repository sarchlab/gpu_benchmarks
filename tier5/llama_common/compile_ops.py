"""Cross-compile the Triton and AITER operators and enumerate Lt selections."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import HERE, cases, selection
from graph import Ptr, calls


def unpack(data):
    # hipcc and hipBLASLt package single-architecture images in Clang bundles.
    if data.startswith(b"CCOB"):
        try:
            from compression.zstd import decompress
        except ImportError:
            from zstandard import decompress
        version, method, size, raw = struct.unpack_from("<HHQQ", data, 4)
        if (version, method, size) != (3, 1, len(data)):
            raise ValueError("expected a Zstd-compressed v3 Clang bundle")
        data = decompress(data[32:])
        if len(data) != raw:
            raise ValueError("incomplete decompression")
    if data.startswith(b"__CLANG_OFFLOAD_BUNDLE__"):
        count, = struct.unpack_from("<Q", data, 24)
        pos = 32
        for _ in range(count):
            off, size, length = struct.unpack_from("<QQQ", data, pos)
            pos += 24
            name = data[pos:pos+length]
            pos += length
            if amd.target().encode() in name:
                data = data[off:off+size]
                break
    if not data.startswith(b"\x7fELF") or data[0x30] != {"gfx942": 0x4c, "gfx950": 0x4f}[amd.target()]:
        raise ValueError(f"expected {amd.target()} ELF")
    return data


def metadata(data, name):
    import msgpack
    from elftools.elf.elffile import ELFFile

    elf = ELFFile(io.BytesIO(data))
    note, = [n for s in elf.iter_sections() if s["sh_type"] == "SHT_NOTE"
             for n in s.iter_notes() if n["n_name"] == "AMDGPU" and n["n_type"] == 32]
    kernels = msgpack.unpackb(note["n_descdata"])["amdhsa.kernels"]
    kernel, = [k for k in kernels if name in k[".name"]]
    if kernel[".wavefront_size"] != 64:
        raise ValueError("requires wave64")
    return kernel


def norm(dtype):
    aiter = HERE.parents[1]/"tier3"/"aiter_rmsnorm"
    subprocess.run([sys.executable, "fetch.py"], check=True, cwd=aiter)
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp)/"norm.co"
        flags = ["-DBF16"] if dtype == "bf16" else []
        subprocess.run(["hipcc", "--genco", f"--offload-arch={amd.target()}", "-O3", "-std=c++20",
                        *flags, "-I"+str(aiter/".aiter"), str(HERE/"rmsnorm.hip"), "-o", str(result)],
                       check=True)
        return unpack(result.read_bytes()), 0


def triton_image(call):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    import ops

    fn = getattr(ops, call.fn)
    types = ["*"+x.dtype if isinstance(x, Ptr) else "*fp32" if x is None else "i32"
             for x in call.args]
    if list(fn.arg_names[len(types):]) != list(call.constants):
        raise ValueError(f"wrong constexpr arguments for {fn}")
    signature = dict(zip(fn.arg_names, types + ["constexpr"]*len(call.constants)))
    src = ASTSource(fn, signature=signature, constexprs=call.constants, attrs={})
    kernel = triton.compile(src, target=GPUTarget("hip", amd.target(), 64),
                            options={"num_warps": 4, "num_stages": 1})
    meta = kernel.metadata
    if meta.num_warps != 4 or meta.global_scratch_size or meta.profile_scratch_size:
        raise ValueError(f"unsupported launch requirements for {fn}")
    return unpack(kernel.asm["hsaco"]), meta.shared


def compile_ops(bundle, selected):
    import triton
    images = bundle/"images"
    images.mkdir(parents=True, exist_ok=True)
    catalog, shapes = {}, set()
    for case in selected:
        for call in calls(case):
            key = call.signature()
            if call.fn == "lt":
                shapes.add(key)
            elif key not in catalog:
                if call.fn == "rmsnorm":
                    data, lds = norm(call.args[0].dtype)
                    meta = metadata(data, "rmsnorm_opus_kernel")
                    trace = "rmsnorm_" + call.args[0].dtype
                else:
                    data, lds = triton_image(call)
                    meta = metadata(data, call.fn)
                    trace = meta[".name"]
                digest = sha256(data).hexdigest()
                (images/(digest+".co")).write_bytes(data)
                catalog[key] = dict(object_sha256=digest, dynamic_lds=lds, metadata=meta, trace=trace)
                print(key, digest, flush=True)
    (bundle/"operators.json").write_text(json.dumps(catalog, sort_keys=True))
    (bundle/"shapes.txt").write_text("".join(s+"\n" for s in sorted(shapes)))
    (bundle/"cases.jsonl").write_text("".join(json.dumps(c)+"\n" for c in cases()))
    versions = dict(arch=amd.target(), triton=triton.__version__, hipcc=subprocess.check_output(["hipcc", "--version"],
                                                                            text=True))
    (bundle/"versions.json").write_text(json.dumps(versions))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--ids", nargs="+", type=int)
    args = ap.parse_args()
    compile_ops(args.bundle, selection(args.ids))
