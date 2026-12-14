"""Pair verified rocPRIM sweep output with one rocprofv3 kernel trace."""
from functools import partial
from pathlib import Path
import sys

from cases import fields, rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blas_common"))
import collector

read_plan = partial(collector.read_plan, fields=fields, rows=rows)
collect = partial(collector.collect, fields=fields,
                  api=lambda case: "rocprim::"+case["operation"], coverage="full", allow_overlap=True)

if __name__ == "__main__":
    collector.cli(read_plan, collect)
