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
    rmw = instructions(clean, "xcd_line_consumer_rmw")
    assert rmw == instructions(diag, "xcd_line_consumer_rmw")
    assert consume == instructions(diag, "xcd_line_consumer")
    assert not any("s_getreg" in op or re.search(r"\bexec\b", op) for op in produce + consume + rmw)
    assert [op.split()[0] for op in produce if op.startswith("global_")] == ["global_store_dword"] * 4
    assert [op.split()[0] for op in consume if op.startswith("global_")] == ["global_load_dword", "global_store_dword"]
    # Each lane sums the pre-update value and writes old+1 to the exact
    # address it read before advancing. The checksum store follows the loop.
    payload_load = "global_load_dword v4, v2, s[4:5]"
    payload_store = "global_store_dword v2, v5, s[4:5]"
    checksum_store = "global_store_dword v1, v3, s[6:7]"
    assert [op for op in rmw if op.startswith("global_")] == [payload_load, payload_store, checksum_store]
    start = rmw.index(payload_load)
    end = next(i for i, op in enumerate(rmw) if op.startswith("s_cbranch_scc1"))
    assert rmw[start:end][-5:] == [
        "s_waitcnt vmcnt(0)", "v_add_u32_e32 v3, v3, v4",
        "v_add_u32_e32 v5, 1, v4", payload_store, "v_add_u32_e32 v2, 0x20000, v2",
    ]
    assert sum(op.startswith("s_getreg_b32") for op in instrumented) == 2
    assert sum(op.startswith("global_store_dwordx2") for op in instrumented) == 1
    # The entire loop is identical, including its branch displacement.
    def loop(ops):
        begin = next(i for i, op in enumerate(ops) if op.startswith("s_andn2_b32"))
        end = next(i for i, op in enumerate(ops) if op.startswith("s_cbranch_scc1"))
        return ops[begin:end + 1]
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
