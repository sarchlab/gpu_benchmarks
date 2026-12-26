"""Compile (never launch) native kernels for gfx942 and gfx950, materialize reproducible HIP arguments."""
import argparse
import base64
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import cases
from plan import make_plan


def compilation_sources():
    root = Path(__file__).resolve().parent
    names = ("cases.py", "plan.py", "params.json", "compile_case.py", "triton_ops.py",
             "attention.py", "tlx_ops.py", "fly_ops.py", "../../common_python/amd_dispatch.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def image_metadata(data):
    from elftools.elf.elffile import ELFFile
    import msgpack
    elf = ELFFile(io.BytesIO(data))
    notes = [n for section in elf.iter_sections() if section["sh_type"] == "SHT_NOTE"
             for n in section.iter_notes() if n["n_name"] == "AMDGPU" and n["n_type"] == 32]
    note, = notes
    meta = msgpack.unpackb(note["n_descdata"])
    if meta["amdhsa.target"].split(":")[0].split("-")[-1] != amd.target():
        raise ValueError(f"requires {amd.target()}")
    kernel, = meta["amdhsa.kernels"]
    if kernel[".wavefront_size"] != 64:
        raise ValueError("requires wave64")
    return kernel


def triton_binary(dsl, op, types, warps, stages, const, divisible):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if dsl == "tlx":
        import tlx_ops
        fn = tlx_ops.gemm
        const = dict(TILE=const["TILE"], DEPTH=stages)
        stages = 1  # TLX manages stages explicitly
    elif op.startswith("attention_"):
        import attention
        fn = getattr(attention, op)
    else:
        import triton_ops
        if op == "pipeline_gemm":
            fn = triton_ops.pipeline_gemm
            const = dict(TILE=const["TILE"], DEPTH=stages)
            stages = 1
        elif op in ("gemm", "fp8_gemm", "split_k"):
            fn = triton_ops.matmul
            const["ATOMIC"] = op == "split_k"
            const["DEPTH"] = stages
        else:
            fn = getattr(triton_ops, op)
    if list(fn.arg_names[len(types):]) != list(const):
        raise ValueError(f"{op} incompatible signature")
    sig = {name: "i32" if dt == "int" else "*" + (amd.fp8_type() if dt == "fp8" else dt)
           for name, dt in zip(fn.arg_names, types)}
    attrs = {(i,): [["tt.divisibility", 16]] for i in divisible}
    sig.update({name: "constexpr" for name in const})
    src = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
    kernel = triton.compile(src, target=GPUTarget("hip", amd.target(), 64),
                            options={"num_warps": warps, "num_stages": stages})
    meta = kernel.metadata
    if meta.num_warps != warps or meta.global_scratch_size or meta.profile_scratch_size:
        raise ValueError(f"{op}: unexpected warp or scratch requirement")
    return kernel.asm["hsaco"], meta.shared, triton.__version__


@lru_cache(maxsize=512)
def compile_image(dsl, op, types, warps, stages, constants, divisible):
    if dsl == "flydsl":
        if os.environ.setdefault("FLYDSL_GPU_ARCH", amd.target()) != amd.target():
            raise ValueError("FLYDSL_GPU_ARCH differs from GPUBENCH_ARCH")
        from fly_ops import fly_binary
        return fly_binary(op, types, warps, dict(constants))
    return triton_binary(dsl, op, types, warps, stages, dict(constants), divisible)


def bind(plan, task, meta, digest, dynamic_lds, dsl):
    wg = [task.warps * 64, 1, 1]
    if (wg[0] > meta[".max_flat_workgroup_size"]
            or list(meta.get(".reqd_workgroup_size", wg)) != wg):
        raise ValueError("compiled workgroup exceeds kernel limit")
    args = bytearray(meta[".kernarg_segment_size"])
    abi = meta[".args"]
    public = [a for a in abi if not a[".value_kind"].startswith("hidden_")]
    if len(public) < len(task.args):
        raise ValueError(f"missing argument in {meta}")
    extra = public[len(task.args):]
    # Triton's optional global/profile scratch slots are null when unused.
    if (len(extra) > (0 if dsl == "flydsl" else 2) or
            any(a[".value_kind"] != "global_buffer" or a[".size"] != 8 for a in extra)):
        raise ValueError(f"unexpected ABI in {meta}")
    pointers = []
    for desc, arg in zip(public, task.args):
        offset = desc[".offset"]
        if isinstance(arg, int):
            if desc[".value_kind"] != "by_value" or desc[".size"] != 4:
                raise ValueError(f"invalid scalar {desc}")
            struct.pack_into("<i", args, offset, arg)
        else:
            if (desc[".value_kind"] != "global_buffer" or desc[".size"] != 8
                    or arg not in plan.buffers or offset+8 > len(args)):
                raise ValueError(f"invalid pointer {desc}")
            pointers.append(dict(offset=offset, buffer=arg, addend=0))
    for a in abi[len(public):]:
        kind = a[".value_kind"]
        fields = {"hidden_grid_dims": 3 if task.grid[2] > 1 else (2 if task.grid[1] > 1 else 1)}
        for i, axis in enumerate("xyz"):
            fields["hidden_block_count_" + axis] = task.grid[i]
            fields["hidden_group_size_" + axis] = wg[i]
        if kind in fields:
            start = a[".offset"]
            args[start:start+a[".size"]] = fields[kind].to_bytes(a[".size"], "little")
    symbol = meta[".name"]
    return dict(kernel=symbol, trace=symbol, object_sha256=digest,
                grid=[a*b for a, b in zip(wg, task.grid)], workgroup=wg,
                dynamic_lds=dynamic_lds, args=base64.b64encode(args).decode(), pointers=pointers)


def save(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def compile_case(case, out, revision):
    plan = make_plan(case)
    launches = []
    for task in plan.launches:
        types = tuple("int" if isinstance(arg, int) else plan.buffers[arg]["dtype"] for arg in task.args)
        # Specialize GEMM row strides and reduction masks exactly where the
        # runtime values permit. Later reduction passes can be shorter than 16.
        specialize = task.name in ("gemm", "fp8_gemm", "pipeline_gemm", "split_k", "reduction")
        divisible = tuple(i for i, arg in enumerate(task.args)
                          if isinstance(arg, str) or (specialize and arg % 16 == 0))
        data, lds, version = compile_image(case["dsl"], task.name, types, task.warps,
                                           task.stages, tuple(task.constants.items()), divisible)
        digest = hashlib.sha256(data).hexdigest()
        meta = image_metadata(data)
        launches.append(bind(plan, task, meta, digest, lds, case["dsl"]))
        save(out / "images" / (digest + ".co"), data)
    record = dict(case, revision=revision, compiler_version=version, sources=compilation_sources(),
                  buffers=list(plan.buffers.values()), launches=launches)
    save(out / "plans" / f"{case['id']}.json", json.dumps(record, sort_keys=True).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--dsl", choices=("triton", "tlx", "flydsl"))
    parser.add_argument("--op")
    parser.add_argument("--ids", nargs="+", type=int)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("specify 40-char source git revision")
    for name in ("images", "plans"):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    count = 0
    for case in cases():
        if ((args.dsl and args.dsl != case["dsl"]) or (args.op and args.op != case["op"])
                or (args.ids and case["id"] not in args.ids)):
            continue
        print(case, flush=True)
        compile_case(case, args.output, args.revision)
        count += 1
    if not count or (args.ids and len(args.ids) != count):
        parser.error("invalid selection")


if __name__ == "__main__":
    main()
