"""Pair verified rocBLAS sweep output with one rocprofv3 kernel trace."""
from functools import partial
from pathlib import Path
import sys

from cases import fields, rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blas_common"))
import collector


def api(case):
    if case["operation"] == "dgemm":
        return "rocblas_dgemm"
    return "rocblas_sgemv" if case["batch_count"] == 1 else "rocblas_sgemv_strided_batched"


read_plan = partial(collector.read_plan, fields=fields, rows=rows)
collect = partial(collector.collect, fields=fields,
                  api=api, coverage="full")

if __name__ == "__main__":
    collector.cli(read_plan, collect)
