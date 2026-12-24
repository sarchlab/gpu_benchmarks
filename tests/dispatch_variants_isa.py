"""Check the linked gfx942 code, including the CP entry 256 bytes past the symbol."""

import hashlib
import json
from pathlib import Path
import struct
import sys


def symbols(image):
    """Read global code and descriptor bytes from the ELF64 dynamic symbols."""
    assert image[:6] == b"\x7fELF\x02\x01"
    start, = struct.unpack_from("<Q", image, 40)
    size, count = struct.unpack_from("<HH", image, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", image, start + i * size) for i in range(count)]
    dynsym, = (s for s in sections if s[1] == 11)  # SHT_DYNSYM
    strings = sections[dynsym[6]][4]
    result = {}
    for pos in range(dynsym[4], dynsym[4] + dynsym[5], dynsym[9]):
        name, _, _, index, addr, length = struct.unpack_from("<IBBHQQ", image, pos)
        if not name:
            continue
        label = image[strings + name:].split(b"\0", 1)[0].decode()
        offset = sections[index][4] + addr - sections[index][3]
        assert label not in result
        result[label] = addr, image[offset:offset + length]
    return result


def check(path):
    table = symbols(path.read_bytes())
    end = [0xbf810000]  # s_endpgm
    wait = [0xbf8cc07f]  # s_waitcnt lgkmcnt(0)
    side = [0xc0020100, 0x10]  # s_load_dword s4, s[0:1], 0x10
    streams = {
        "bare": end, "unused_args": end, "same_end": end,
        "cp_end": end + [0xbf800000] * 63 + end,
        "one_read": side + wait + end,
        "arg_only": [0xc0020140, 0x24] + side + [0xc00a0200, 0] + wait + end,
    }
    manifest = json.loads(path.with_name("params.json").read_text())
    kernels = manifest["kernels"]
    assert kernels == list(streams) + ["stencil2d_kernel"]
    assert set(table) == set(kernels) | {name + ".kd" for name in kernels}

    for symbol in kernels:
        addr, code = table[symbol]
        descriptor, data = table[symbol + ".kd"]
        assert len(data) == 64 and descriptor + struct.unpack_from("<q", data, 16)[0] == addr, symbol
        size = {"bare": 0, "unused_args": 20}.get(symbol, 280)
        assert struct.unpack_from("<I", data, 8)[0] == size, symbol
        preload = 5 if symbol == "cp_end" else 0
        assert struct.unpack_from("<H", data, 58)[0] == preload, symbol  # also offset=0
        user_sgprs = (data[52] >> 1) & 31
        assert user_sgprs == (2 if size else 0) + preload, symbol
        assert bool(data[56] & 8) == bool(size), symbol  # kernarg pointer
        if symbol in ("one_read", "arg_only"):
            _, control = table["same_end.kd"]
            # Only the relative code address changes across the three descriptors.
            assert data[:16] + data[24:] == control[:16] + control[24:], symbol
        if symbol in streams:
            words = streams[symbol]
            assert code == struct.pack(f"<{len(words)}I", *words), symbol
        else:
            # 312 bytes of the reference SHOC stencil, ROCm 10.2 gfx942.
            assert hashlib.sha256(code).hexdigest() == (
                "36312d0ba3a7b8ca211e613c3566a410e212774f99ea3f5bdc2cc5258fec70d6"
            ), symbol
    print("Verified all seven dispatch variants and kernarg descriptors")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
