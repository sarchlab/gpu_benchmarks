"""Apply the dispatch collector's exact omissions to the CU and gfx942 plans."""
import json
from pathlib import Path

TABLE = Path(__file__).resolve().parents[1] / "cmd/gpubench/mi300x_deferred.json"


def select_cases(rows, *, full):
    if full:
        yield from rows
        return

    tables = json.loads(TABLE.read_text())
    omitted = {name: {tuple(row) for row in table["defer"]} for name, table in tables.items()}
    for row in rows:
        name = row["benchmark"]
        if name in tables:
            columns = tables[name]["columns"]
            params = row["params"]
            if params.keys() - {"vector_add_warmup"} != set(columns):
                raise ValueError(f"{name}: changed MI300X workload dimensions")
            if tuple(params[k] for k in columns) in omitted[name]:
                continue
        yield row
