"""Download the exact torch-free AITER sources, checking cached files too."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REV = "3ac62c8c470be1bb19582c351044d36311e043cf"  # ROCm/aiter v0.1.32
ROOT = Path(__file__).resolve().parent


def fetch():
    for name, digest in json.loads((ROOT / "sources.json").read_text()).items():
        path = ROOT.parent / ".aiter-cache" / name.removeprefix("csrc/")
        if path.exists() and sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(f"https://raw.githubusercontent.com/ROCm/aiter/{REV}/{name}", timeout=60) as r:
            data = r.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected content for {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(data)
        Path(out.name).replace(path)


if __name__ == "__main__":
    fetch()
