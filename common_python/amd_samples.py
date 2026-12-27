"""Independent native worker runs for the DSL and generation collectors."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import amd_dispatch as amd


def measure_worker(out, case, repeats, warmup, command, pair):
    """Run one case per process. Pair each trace before assigning the outer repetition."""
    env = dict(os.environ, GPUBENCH_CLOCK_OBJECTS=str(amd.objects(out)),
               BENCH_PARAM_vector_add_warmup=str(warmup).lower())
    rows = []
    for rep in range(1, repeats + 1):
        # Leave interrupted attempts for diagnosis. Never reuse their raw trace.
        folder = Path(tempfile.mkdtemp(dir=out, prefix=f"trace-{case['id']}-r{rep}-"))
        reports = folder / "runs.jsonl"
        cmd = [amd.profiler(), "--kernel-trace", "--output-format", "csv", "-d", str(folder),
               "--", sys.executable, *command(reports)]
        with (folder / "profile.log").open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=log, check=True)
        trace, = folder.rglob("*kernel_trace.csv")
        for row in pair(trace, reports, [case], 1, warmup=warmup):
            if ("object_sha256" in row) != (amd.timer() == "wave-clock"):
                raise ValueError("dispatch timer does not match campaign")
            rows.append(dict(row, repetition=rep))
    if amd.timer() == "wave-clock":
        return list(amd.medians(rows, ("id", "launch"), repeats))
    return rows
