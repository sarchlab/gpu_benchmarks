"""Tiny synthetic AMD wave-clock records for CPU-only collector tests."""
import csv
import hashlib


def clocked(row, duration=100):
    record = {k:v for k,v in row.items() if k not in ('Start_Timestamp','End_Timestamp')}
    name = record['Kernel_Name'].split('(')[0]
    return dict(record, Duration_ns=duration, Kernel_Symbol=name,
                Object_SHA256=hashlib.sha256(name.encode()).hexdigest(), Source_SHA256='a'*64,
                GPU_Arch='gfx942', Private_Segment_Size=0, Group_Segment_Size=0,
                Kernarg_Storage='gpu-coarse', Wave_Log_Storage='gpu-coarse')


def marked(path, names, reps=5):
    records = []
    for i in range(1, reps+1):
        for name in ('lt_begin', *names, 'lt_end'):
            row = dict(Agent_Id=1, Queue_Id=3, Dispatch_Id=len(records)+1, Kernel_Name=name,
                       Grid_Size_X=256, Grid_Size_Y=1, Grid_Size_Z=1,
                       Workgroup_Size_X=256, Workgroup_Size_Y=1, Workgroup_Size_Z=1)
            records.append(clocked(row, i*10))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(reversed(records))


def worker_fixture(folder, timer):
    """A tiny profiler that execs a real Python test worker for every sample."""
    profiler = folder / "profiler"
    profiler.write_text('#!/bin/sh\nwhile [ "$1" != -- ]; do shift || exit 1; done\nshift\nexec "$@"\n')
    profiler.chmod(0o755)
    # Keep two dispatches in the same measured sequence. The local repetition
    # and dispatch counters intentionally restart in every worker process.
    trace = folder / "template.csv"
    marked(trace, ["embed", "finish"], reps=1)
    if timer == "rocprofv3":
        with trace.open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            start = int(row["Dispatch_Id"]) * 100
            del row["Duration_ns"]
            row.update(Start_Timestamp=start, End_Timestamp=start + 15)
        with trace.open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    (folder / "worker.py").write_text("""
import json, os, shutil, sys
from pathlib import Path
if '--log' in sys.argv:
    lib, bundle, reps, case, flag, log = sys.argv[1:]
else:
    lib, bundle, log, reps, case = sys.argv[1:]
assert reps == '1'
path = Path(log)
assert not path.exists()
shutil.copy(Path(bundle)/'template.csv', path.parent/'kernel_trace.csv')
with (Path(bundle)/'pids').open('a') as f:
    print(case, os.getpid(), file=f)
result = dict(id=int(case), repetition=1, verified=True)
if '--log' not in sys.argv:
    different = (Path(bundle)/'vary').exists() and '-r2-' in path.parent.name
    result.update(tokens=[int(different)], maxima=[0.9])
path.write_text(json.dumps(result))
""")
    return profiler


def worker_case(i):
    launches = [dict(trace=k, kernel=k, grid=[256, 1, 1], workgroup=[256, 1, 1],
                     object_sha256="a"*64) for k in ("embed", "finish")]
    return dict(id=i, size=256, launches=launches, batch=1, generated=1, vocab=16)
