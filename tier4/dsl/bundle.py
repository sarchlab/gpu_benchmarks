"""Generate expected values offline and seal a portable, checksummed MI300X bundle."""
import argparse
import hashlib
import json
import re
from multiprocessing import Pool
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import cases
from compile_case import save, compilation_sources
from plan import make_plan

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {**compilation_sources(), "oracle.py":digest(HERE / "oracle.py"),
            "bundle.py":digest(HERE / "bundle.py")}


def build_record(job):
    from oracle import expected, host_input
    folder, case = job
    name = f"{case['id']}.json"
    record = json.loads((folder / "plans" / name).read_text())
    if record.pop("sources") != compilation_sources():
        raise ValueError(f"source changed after compilation: {name}")
    if any(record[k] != case[k] for k in case):
        raise ValueError(f"wrong case {name}")
    buffers = record["buffers"]
    if buffers != list(make_plan(case).buffers.values()):
        raise ValueError(f"wrong buffers {name}")
    inputs = {b["name"]: host_input(b) for b in buffers if b["role"] == "input"}
    values = expected(record, inputs)
    for buf in buffers:
        if buf["role"] == "output":
            buf["expected"] = values[buf["name"]]
    path = folder / "catalog" / name
    save(path, json.dumps(record, sort_keys=True, allow_nan=False).encode())
    compiler = "flydsl" if record["dsl"] == "flydsl" else "triton"
    return record["revision"], name, digest(path), compiler, record["compiler_version"]


def index(folder):
    data = json.loads((folder / "index.json").read_text())
    if (not re.fullmatch("[0-9a-f]{40}", data["revision"])
            or set(data["catalog"]) != {str(c["id"]) + ".json" for c in cases()}
            or any(not re.fullmatch("[0-9a-f]{64}", sha) for sha in data["catalog"].values())):
        raise ValueError("bad compiler bundle index")
    if data.get("arch", "gfx942") != amd.target():
        raise ValueError("wrong compiler bundle architecture")
    # The published v1.4 MI300X index pre-dates the parameter-default
    # change. Its catalog digests, case values, images and reference outputs
    # are still checked individually. Never accept other stale indexes.
    v14 = "2d32ab9c8fa56ab3c4d6310c6e40b58bc04606993fa946bb8a595ece6525efab"
    if data["sources"] != sources() and digest(folder / "index.json") != v14:
        raise ValueError("compiler or reference sources differ from bundle")
    return data


def read_record(folder, data, case):
    name = f"{case['id']}.json"
    path = folder / "catalog" / name
    if digest(path) != data["catalog"][name]:
        raise ValueError(f"catalog hash mismatch: {name}")
    record = json.loads(path.read_text())
    if record["revision"] != data["revision"] or any(record[key] != case[key] for key in case):
        raise ValueError(f"stale plan: {name}")
    return record


def check_images(folder, records):
    from elftools.elf.elffile import ELFFile
    from compile_case import image_metadata
    import io
    seen = {}
    pipelines = {}
    for record in records:
        for task in record["launches"]:
            sha = task["object_sha256"]
            if sha not in seen:
                blob = (folder / "images" / (sha + ".co")).read_bytes()
                if hashlib.sha256(blob).hexdigest() != sha:
                    raise ValueError(f"object hash mismatch: {sha}")
                meta = image_metadata(blob)
                if meta[".private_segment_fixed_size"]:
                    raise ValueError(f"unsupported scratch allocation {sha}")
                text = ELFFile(io.BytesIO(blob)).get_section_by_name(".text").data()
                seen[sha] = meta[".name"], hashlib.sha256(text).hexdigest()
            if task["kernel"] != seen[sha][0]:
                raise ValueError(f"symbol mismatch: {sha}")
            if record["op"] == "pipeline_gemm":
                p = record["params"]
                key = (record["dsl"], p["dtype"], p["tile"], record["size"])
                depths = pipelines.setdefault(key, {})
                if seen[sha][1] in depths.values():
                    raise ValueError(f"pipeline depths compiled identically: {key}")
                depths[p["stages"]] = seen[sha][1]
    return len(seen)


def seal(folder, jobs):
    (folder / "catalog").mkdir(parents=True, exist_ok=True)
    with Pool(jobs) as pool:
        rows = pool.map(build_record, [(folder, c) for c in cases()], chunksize=1)
    revision, = {r[0] for r in rows}
    versions = {}
    for _, _, _, compiler, version in rows:
        if versions.setdefault(compiler, version) != version:
            raise ValueError(f"mixed {compiler} versions")
    data = dict(revision=revision, arch=amd.target(), sources=sources(), compiler_versions=versions,
                catalog={row[1]: row[2] for row in rows})
    count = check_images(folder, (read_record(folder, data, case) for case in cases()))
    save(folder / "index.json", json.dumps(data, sort_keys=True).encode())
    print(f"{len(rows)} cases, {count} native objects")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    seal(args.folder, args.jobs)
