"""Build the shape-specific hipBLASLt catalog using the MI300X SDK."""
import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import HERE
from compile_ops import unpack


def parse(path, shapes):
    solutions = {}
    for line in path.read_text().splitlines():
        key, kernel, grid, wg, lds, sync, raw = line.split("\t")
        dt, *dimensions = key.split()
        m, n, k = map(int, dimensions)
        data = bytes.fromhex(raw)
        sync = int(sync)
        if (key not in shapes or key in solutions or dt not in ("fp16", "bf16") or
                sync < 0 or len(data) not in ((156, 192) if sync else (136, 172)) or
                struct.unpack_from("<4I", data, 16) != (n, m, 1, k) or
                not kernel.startswith("Cijk_Alik_Bljk_"+("HHS" if dt == "fp16" else "BBS"))):
            raise ValueError(f"unexpected Lt layout for {key}")
        pointers = [dict(buffer=name, offset=i, addend=0)
                    for i, name in ((32, "w"), (40, "x"), (72, "out"), (80, "out"))]
        if sync:
            split = 104 if len(data) == 156 else 140
            pointers.append(dict(buffer="out", offset=split, addend=0))
            pointers.append(dict(buffer="synchronizer", offset=split+8, addend=0, bytes=sync))
        if any(data[p["offset"]:p["offset"]+8] != bytes(8) for p in pointers):
            raise ValueError("unrelocated pointer")
        solutions[key] = dict(kernel=kernel, trace=kernel, grid=list(map(int, grid.split(","))),
                              workgroup=list(map(int, wg.split(","))), dynamic_lds=int(lds),
                              args=base64.b64encode(data).decode(), pointers=pointers)
    if solutions.keys() != set(shapes):
        raise ValueError("incomplete Lt selections")
    return solutions


def extract(library, folder, solutions):
    from elftools.elf.elffile import ELFFile

    needed = {sol["kernel"] for sol in solutions.values()}
    objects = {}
    for path in sorted(library.glob(f"TensileLibrary_*_Alik_Bljk_Cijk_Dijk_{amd.target()}.co")):
        if not needed:
            break
        if not path.name.startswith(("TensileLibrary_HH_HH_", "TensileLibrary_BB_BB_")):
            continue
        elf = unpack(path.read_bytes())
        symbols = ELFFile(io.BytesIO(elf)).get_section_by_name(".dynsym")
        names = {symbol.name for symbol in symbols.iter_symbols()} & needed
        if names:
            digest = sha256(elf).hexdigest()
            (folder/(digest+".co")).write_bytes(elf)
            for name in names:
                objects[name] = digest
            needed -= names
    if needed:
        raise ValueError(f"missing Lt kernel in {library}: {next(iter(needed))}")
    for sol in solutions.values():
        sol["object_sha256"] = objects[sol["kernel"]]


def select(bundle):
    shapes = bundle/"shapes.txt"
    if not shapes.stat().st_size:
        return
    archive = bundle/"lt.tsv"
    with tempfile.TemporaryDirectory() as tmp:
        tool = Path(tmp)/"select_lt"
        subprocess.run(["hipcc", f"--offload-arch={amd.target()}", "-std=c++17", "-O2",
                        str(HERE/"select_lt.hip"), "-Wl,--export-dynamic",
                        "-lhipblaslt", "-lrocprofiler-sdk", "-o", str(tool)], check=True)
        with shapes.open() as source, archive.open("w") as out:
            subprocess.run([str(tool)], stdin=source, stdout=out, check=True)


def package(bundle, library):
    shapes = (bundle/"shapes.txt").read_text().splitlines()
    solutions = parse(bundle/"lt.tsv", shapes)
    extract(library, bundle/"images", solutions)
    (bundle/"lt.json").write_text(json.dumps(solutions, sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--from-tsv", action="store_true", help="reuse the bundle's unmodified Lt selection log")
    ap.add_argument("--library", type=Path, default=Path("/opt/rocm/lib/hipblaslt/library") / amd.target())
    args = ap.parse_args()
    if not args.from_tsv:
        select(args.bundle)
    if (args.bundle/"shapes.txt").stat().st_size:
        package(args.bundle, args.library)
