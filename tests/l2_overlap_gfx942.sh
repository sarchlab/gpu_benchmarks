#!/usr/bin/env bash
# Cross-build the actual executable and verify its embedded code object.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
llvm=${ROCM_LLVM:-/opt/rocm/llvm/bin}
hipcc --version
"$llvm/llvm-objdump" --version | head -n 1
c++ --version | head -n 1
c++ -std=c++14 -fsanitize=undefined -fno-sanitize-recover=undefined "$root/tests/l2_overlap_host.cpp" -o "$work/host"
"$work/host"
make -C "$root/tier1/l2_overlap/hip" PLATFORM=rocm
"$llvm/llvm-objcopy" --dump-section ".hip_fatbin=$work/bundle" "$root/tier1/l2_overlap/hip/l2_overlap"
"$llvm/clang-offload-bundler" -type=o -unbundle -targets=hipv4-amdgcn-amd-amdhsa--gfx942 \
    -input="$work/bundle" -output="$work/gfx942.hsaco"
"$llvm/llvm-objdump" -d "$work/gfx942.hsaco" > "$work/disassembly"
python3 "$root/tests/l2_overlap_isa.py" "$work/disassembly"
