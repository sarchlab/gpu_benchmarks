"""Check that both controls have exactly the instrumentation traffic."""
import re
import subprocess
import sys
from pathlib import Path


def verify(objdump, obj):
    name = obj.stem
    listing = subprocess.check_output([objdump, "-d", str(obj)], text=True)
    body = listing.split(f"<{name}>:", 1)[1].split("s_endpgm", 1)[0]
    mem = re.findall(r"^\s*(global_(?:load|store)_dword)\s+([^/\n]+)", body, re.M)
    payload = [(op, args) for op, args in mem if "s[4:5]" in args]
    status = [(op, args) for op, args in mem if "s[6:7]" in args]
    expected = {
        "global_memory_read": ["global_load_dword"] * 5,
        "global_memory_write": ["global_store_dword"] * 5,
        "global_memory_control_read": [],
        "global_memory_control_write": [],
    }
    if [op for op, _ in payload] != expected[name] or [op for op, _ in status] != ["global_store_dword"]:
        raise ValueError(f"{name}: unexpected payload or status instructions: {mem}")
    if len(mem) != len(payload) + len(status):
        raise ValueError(f"{name}: unexpected global memory base")
    print(f"{name}: {len(payload)} payload instruction(s) in bundle, one status store")


if __name__ == "__main__":
    for arg in sys.argv[2:]:
        verify(sys.argv[1], Path(arg))
