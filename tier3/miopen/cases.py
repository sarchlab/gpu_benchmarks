"""Print the sweep TSV or the embedded C++ case table."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blas_common"))
import manifest

fields = ("size", "operation", "kernel_size", "solver")
rows = manifest.load(__file__, fields, 84)

if __name__ == "__main__":
    manifest.emit(fields, rows)
