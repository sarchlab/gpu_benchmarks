"""Check memory operation, explicit VMEM wait, and 64-bit address movement in the actual ELF."""
from pathlib import Path
import re
import subprocess
import sys


def check(tool, elf, write):
    text = subprocess.check_output([tool, "-d", elf], text=True)
    name = Path(elf).stem
    listing = text.split(f"<{name}>:", 1)[1].split("s_endpgm", 1)[0]
    ops = [s.strip().split("//")[0].strip() for s in listing.splitlines() if "//" in s]
    memory = [s for s in ops if s.startswith("global_")]
    if write:
        assert memory == ["global_store_dword v0, v2, s[4:5]"], memory
    else:
        assert memory == ["global_load_dword v1, v0, s[4:5]", "global_store_dword v0, v2, s[6:7]"], memory
        i = ops.index(memory[0])
        assert ops[i + 1:i + 3] == ["s_waitcnt vmcnt(0)", "v_add_u32_e32 v2, v1, v2"], ops
    source = "s[6:7]" if write else "s[8:9]"
    assert f"s_lshr_b64 s[8:9], {source}, 7" in ops, ops
    i = ops.index(memory[0]) + (1 if write else 3)
    assert ops[i] in ("s_add_u32 s4, s4, 0x80", "s_add_u32 s4, s4, 128"), ops
    assert ops[i + 1] == "s_addc_u32 s5, s5, 0"
    assert any(re.fullmatch(r"s_cbranch_scc1 .+", s) for s in ops)
    print(name, "verified")


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2], False)
    check(sys.argv[1], sys.argv[3], True)
