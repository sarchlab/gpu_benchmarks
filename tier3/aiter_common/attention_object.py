"""Pin an original CDNA AITER object and emit its exact bytes for hipModuleLoadData."""
from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen

from fetch import REV
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
from amd_dispatch import target

IMAGES = {
    "aiter_flash_attention": (
        "fmha_v3_fwd/MI300/fwd_hd128_bf16_causal_rtne.co",
        "ae0c7e5705cbde27a61dfcc71fb9be39dc48c7614098c4c2a3cf3f073add9bf5"),
    "aiter_paged_attention": (
        "pa/pa_bf16_noquant_gqa8_1tg_4w.co",
        "046d4071624f60d7703f680e14fb4f463752a0919b1eb4c3fb91f92d4db49cd2"),
}


MI355X_IMAGES = {
    "aiter_flash_attention": (
        "fmha_v3_fwd/fwd_hd128_bf16_causal.co",
        "2800ae3552b778f12d535bed799776568de3504eeae8439bcfd2cf45ca4a72c9"),
    "aiter_paged_attention": (
        "pa/pa_bf16_noquant_gqa8_1tg_4w.co",
        "7703eae8d9ce9144052eabaa99846743352a6930c560f7bb06234f470391df1d"),
}


def build(name):
    arch = target()
    remote, digest = (MI355X_IMAGES if arch == "gfx950" else IMAGES)[name]
    path = Path(name + (".gfx950" if arch == "gfx950" else "") + ".hsaco")
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(f"https://raw.githubusercontent.com/ROCm/aiter/{REV}/hsa/{arch}/{remote}",
                     timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"{path} differs from the pinned {arch} code object")
    if not path.exists():
        path.write_bytes(data)
    for i in range(0, len(data), 16):
        print(", ".join(map(str, data[i:i+16])) + ",")


if __name__ == "__main__":
    build(sys.argv[1])
