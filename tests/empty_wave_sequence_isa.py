"""Check the actual AMD device entry embedded in the HIP executable."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check_entry(listing):
    # LLVM can place padding after s_endpgm. No instruction beyond this
    # unconditional terminator is reachable from the entry point.
    match = re.search(r"^([\da-fA-F]+) <empty_wave>:\n[ \t]*s_endpgm[ \t]+"
                      r"// ([\da-fA-F]+):[ \t]+BF810000[ \t]*$", listing, re.M | re.I)
    if not match or int(match[1], 16) != int(match[2], 16):
        raise ValueError("empty_wave must begin and terminate with s_endpgm")
    print(match[0])


def check_binary(llvm, binary):
    with tempfile.TemporaryDirectory() as work:
        fat = Path(work) / "hip.fat"
        obj = Path(work) / "device.hsaco"
        subprocess.run([llvm / "llvm-objcopy", f"--dump-section=.hip_fatbin={fat}",
                        binary, Path(work) / "copy"], check=True)
        bundler = llvm / "clang-offload-bundler"
        targets = subprocess.check_output([bundler, "--list", "--type=o", f"--input={fat}"],
                                          text=True).split()
        device = [t for t in targets if not t.startswith("host-")]
        if len(device) != 1 or not re.fullmatch(r"hip\w*-amdgcn-amd-amdhsa--gfx942", device[0]):
            raise ValueError(f"expected one gfx942 device target, found {targets}")
        subprocess.run([bundler, "--unbundle", "--type=o", f"--targets={device[0]}",
                        f"--input={fat}", f"--output={obj}"], check=True)
        check_entry(subprocess.check_output([llvm / "llvm-objdump", "-d", obj], text=True))


if __name__ == "__main__":
    check_binary(Path(sys.argv[1]), Path(sys.argv[2]))
