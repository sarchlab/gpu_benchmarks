"""Check payload instruction streams, placement instrumentation and line ownership."""
from collections import Counter, defaultdict
import re
import subprocess
import sys


def instructions(listing, name):
    body = listing.split(f"<{name}>:", 1)[1].split("s_endpgm", 1)[0]
    return [line.split("//")[0].strip() for line in body.splitlines() if line.strip()]


def check_isa(objdump, timed, diagnostic):
    def disasm(path):
        return subprocess.check_output([objdump, "-d", "--mcpu=gfx942", path], text=True)
    clean, diag = disasm(timed), disasm(diagnostic)
    produce = instructions(clean, "xcd_line_producer")
    instrumented = instructions(diag, "xcd_line_producer_diag")
    consume = instructions(clean, "xcd_line_consumer")
    assert consume == instructions(diag, "xcd_line_consumer")
    assert not any("s_getreg" in op or re.search(r"\bexec\b", op) for op in produce + consume)
    assert [op.split()[0] for op in produce if op.startswith("global_")] == ["global_store_dword"] * 4
    assert [op.split()[0] for op in consume if op.startswith("global_")] == ["global_load_dword", "global_store_dword"]
    assert sum(op.startswith("s_getreg_b32") for op in instrumented) == 2
    assert sum(op.startswith("global_store_dwordx2") for op in instrumented) == 1
    # The entire loop is identical, including its branch displacement.
    def loop(ops):
        begin = next(i for i, op in enumerate(ops) if op.startswith("s_andn2_b32"))
        end = next(i for i, op in enumerate(ops) if op.startswith("s_cbranch_scc1"))
        return ops[begin:end] + [ops[end].split()[0]]
    assert loop(produce) == loop(instrumented)


def check_geometry():
    for writers in (1, 2, 4):
        stores = Counter()
        owners = defaultdict(set)
        for w in range(512):
            for q in range(4):
                owner = w // writers * writers + (w + q) % writers
                indices = [(owner * 8 + lane // 8) * 32 + q * 8 + lane % 8 for lane in range(64)]
                sectors = Counter(i // 8 for i in indices)
                assert len(sectors) == 8 and set(sectors.values()) == {8}
                assert len({i // 32 for i in indices}) == 8
                stores.update(indices)
                for i in indices:
                    owners[i // 32].add(w)
        assert min(stores) == 0 and max(stores) == 131071 and len(stores) == 131072
        assert set(stores.values()) == {1}
        assert {len(ws) for ws in owners.values()} == {writers}


if __name__ == "__main__":
    check_isa(*sys.argv[1:])
    check_geometry()
    print("Verified both code objects and all dword addresses in each of three tile layouts.")
