"""Fetch the five torch-free AITER headers and license for this benchmark."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REV = "3ac62c8c470be1bb19582c351044d36311e043cf"  # ROCm/aiter v0.1.32
FILES = {
    "LICENSE": "0baca809927cad448401b252ce3bae12687c2987597ad7088cf3423f872d5bcd",
    "rmsnorm.h": "558df0867e6868c93056cae3cc89263468dab1c033ab4c3c5d9dcfd04ab7ca02",
    "opus/hip_minimal.hpp": "57b91fa1f071186edce3ab39fecb84e8be55185047bce7d127ee566ecda6ff74",
    "opus/rmsnorm_opus_kernel.hpp": "050f57f1fa2196b08bd8937f22cf1789b9dc9835952ef11c1ed8eb2d306435b3",
    "opus/opus.hpp": "0685a9c866d793e810450162232b90c781a3b93817c9ffaba6f11e5c4b8c5a92",
    "opus/dtypes.hpp": "8a40bd239520d390e6a708dfaaf65099166d4395487d6fc7bac240131c75e7c5",
}


def fetch():
    for name, digest in FILES.items():
        path = Path(".aiter") / name
        if path.exists() and sha256(path.read_bytes()).hexdigest() == digest:
            continue
        source = name if name == "LICENSE" else "csrc/include/" + name
        with urlopen(f"https://raw.githubusercontent.com/ROCm/aiter/{REV}/{source}", timeout=60) as r:
            data = r.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected AITER content for {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


if __name__ == "__main__":
    fetch()
