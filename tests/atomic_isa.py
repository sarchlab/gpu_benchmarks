"""Check the seven wave64 loops and the executable's device target."""
from pathlib import Path
import re
import subprocess
import sys

from strided_write_isa import check_offload_targets


def check(listing):
    operations = {
        "add_u32": ["global_atomic_add"],
        "add_f32": ["global_atomic_add_f32"],
        "min_u32": ["global_atomic_umin"],
        "cas_u32": ["global_atomic_add", "global_atomic_cmpswap"],
    }
    for op, expected in operations.items():
        for returned in ([True] if op == "cas_u32" else [True, False]):
            name = "atomic_" + op + ("_ret" if returned else "")
            body = listing.split("<" + name + ">:", 1)[-1].split("s_endpgm", 1)[0]
            atomics = re.findall(r"^\s*(global_atomic_\w+)([^/\n]*)", body, re.M)
            if ([a for a, _ in atomics] != expected or
                    any(("sc0" in args.split()) != returned for _, args in atomics) or
                    body.count("global_store_dword") != int(returned) or
                    body.count("s_cbranch_scc1") != 1 or "exec" in body or
                    "<" + name + ">:" not in listing):
                raise ValueError(f"{name}: unexpected atomic loop\n{body[:1800]}")
            print(name, expected)


if __name__ == "__main__":
    llvm = Path(sys.argv[1])
    check(subprocess.check_output([llvm / "llvm-objdump", "-d", sys.argv[2]], text=True))
    check_offload_targets(llvm, sys.argv[3])
