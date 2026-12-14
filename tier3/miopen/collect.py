"""Match MIOpen operator calls to all measured rocprofv3 dispatches."""
from functools import partial
import json
from pathlib import Path
import sys

from cases import fields, rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blas_common"))
import collector

read_plan = partial(collector.read_plan, fields=fields, rows=rows)


def api(case):
    if case["operation"] == "batchnorm":
        return "miopenBatchNormalizationForwardInference"
    return "miopenConvolutionForwardImmediate"


def selection(event):
    alg = event["algorithm"]
    sid = event["solution_id"]
    workspace = event["workspace_bytes"]
    if type(sid) is not int or type(workspace) is not int or workspace < 0:
        raise ValueError("invalid solution ID or workspace size")
    solver = event["solver"]
    if event["operation"] == "batchnorm":
        if solver != "native" or alg != "bn_spatial" or sid or workspace:
            raise ValueError("unexpected batch normalization selection")
        preferred = 0
    else:
        if solver not in {"direct", "implicit_gemm"} or alg != solver or sid <= 0:
            raise ValueError("unexpected convolution family")
        preferred = 85 if solver == "direct" else (138 if event["operation"] == "conv3d" else 137)
    if event["fallback"] is not (sid != preferred):
        raise ValueError("inconsistent fallback flag")
    return dict(algorithm=alg, solution_id=sid, fallback=event["fallback"], workspace_bytes=workspace)


def collect(trace, stdout, plan, repeats, gaps_path=None):
    samples = collector.collect(trace, stdout, plan, repeats, gaps_path,
                                fields=fields, api=api, coverage="full", allow_overlap=True)
    # The shared collector checks that every case has one matching info record.
    choices = {}

    def key(row):
        return tuple(row[f] for f in fields)

    for line in stdout.read_text().splitlines():
        if line.strip():
            event = json.loads(line)
            if event["type"] == "info":
                choices[key(event)] = selection(event)
    return [dict(sample, **choices[key(sample)]) for sample in samples]


if __name__ == "__main__":
    collector.cli(read_plan, collect)
