"""Check the measurement-defining instructions in each generated gfx942 symbol."""
import json
import re
import subprocess
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(symbol, disasm):
    lines = disasm.split("s_endpgm", 1)[0].splitlines()
    inst = [line.split("//", 1)[0].strip() for line in lines if "//" in line]
    if symbol == "cu_grid_empty":
        require(not inst, f"{symbol}: expected only s_endpgm")
        return
    require(sum(i.startswith("global_store_dword") and "s[6:7]" in i for i in inst) == 1,
            f"{symbol}: expected a single instrumentation store")
    require(sum(i.startswith("s_sub_u32 s8, s8, 1") for i in inst) == 1,
            f"{symbol}: missing unique round decrement")
    start = next(i for i, s in enumerate(inst) if s.startswith("s_sub_u32 s8, s8, 1"))
    require(inst[start+1].startswith("s_cmp_lg_u32") and inst[start+2].startswith("s_cbranch_scc1"),
            f"{symbol}: invalid loop back edge")
    if symbol.startswith("cu_vmem_"):
        op, n = re.fullmatch(r"cu_vmem_(read|write|control_read|control_write)_k(\d+)", symbol).groups()
        k = int(n)
        mem = [i for i in inst if i.startswith("global_") and "s[12:13]" in i]
        expected = k if op in ("read", "write") else 0
        require(len(mem) == expected, f"{symbol}: wrong number of VMEM payload operations")
        wait = inst.index("s_waitcnt vmcnt(0)")
        if mem:
            mnemonic = "global_load_dword" if op == "read" else "global_store_dword"
            require(all(i.startswith(mnemonic) for i in mem) and inst[wait-k:wait] == mem,
                    f"{symbol}: payload instructions must be consecutive immediately before the wait")
            if op == "read":
                require(len({i.split(",")[0] for i in mem}) == k,
                        f"{symbol}: destinations must be independent")
        require(wait < start and inst.count("s_waitcnt vmcnt(0)") == 2,
                f"{symbol}: expected one group drain and one final status drain")
    elif symbol.startswith("cu_loop_"):
        counts = re.search(r"_(serial|independent)_k(\d+)$", symbol)
        if counts:
            dep, k = counts.groups()
            k = int(k)
            step = 4 if "_index_" in symbol else 1
            updates = re.findall(rf"v_add_u32(?:_e32)? v([4-7]), {step}, v\1$", "\n".join(inst[:start]), re.M)
            require([int(x) for x in updates] == [4 + (j % 4 if dep == "independent" else 0) for j in range(k)],
                    f"{symbol}: wrong number or dependency of register updates")
        branches = sum(i.startswith("s_cbranch") for i in inst)
        require(branches == (2 if "address_" in symbol or "compare_branch" in symbol else 1),
                f"{symbol}: wrong number of conditional branches")
    else:
        updates = [i for i in inst[:start] if re.match(r"v_add_u32(?:_e32)? v4, 0x100, v4$", i)]
        require(len(updates) == 4, f"{symbol}: expected four addresses per iteration")


def main(objdump, manifest, obj):
    symbols = json.loads(Path(manifest).read_text())["kernels"]
    listing = subprocess.check_output([objdump, "-d", obj], text=True)
    sections = re.split(r"(?m)^[\da-f]+ <(\w+)>:$", listing)
    bodies = dict(zip(sections[1::2], sections[2::2]))
    for symbol in symbols:
        verify(symbol, bodies[symbol])
    print(f"verified {len(symbols)} symbols in {obj}")


if __name__ == "__main__":
    main(*sys.argv[1:])
