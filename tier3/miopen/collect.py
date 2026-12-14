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
    if event["operation"] == "batchnorm":
        if alg != "bn_spatial" or sid or workspace:
            raise ValueError("unexpected batch normalization selection")
    elif alg not in {"direct", "implicit_gemm", "gemm", "winograd", "fft"} or sid <= 0:
        raise ValueError("invalid convolution selection")
    if event["fallback"] is not (alg not in {"direct", "bn_spatial"}):
        raise ValueError("inconsistent fallback flag")
    return dict(algorithm=alg, solution_id=sid, fallback=event["fallback"], workspace_bytes=workspace)


def collect(trace, stdout, plan, repeats, gaps_path=None):
    samples = collector.collect(trace, stdout, plan, repeats, gaps_path,
                                fields=fields, api=api, coverage="full")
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
