GPUBENCH_ARCH ?= gfx942
PLATFORM ?= rocm
HIPCC ?= hipcc
HIPFLAGS ?= -O3 --offload-arch=$(GPUBENCH_ARCH)
.PHONY: all clean headers
ifeq ($(PLATFORM),cuda)
all:
	@echo "Skipping ROCm-only aiter_rmsnorm"
else
all: aiter_rmsnorm
endif

headers:
	python3 fetch.py

cases.inc: params.json cases.py
	python3 cases.py --header > $@.tmp && mv $@.tmp $@

aiter_rmsnorm: aiter_rmsnorm.hip cases.inc headers ../../common_hip/bench_timing.h ../../common_hip/bench_warmup.h ../../common_hip/hip_cuda_compat.h
	mkdir -p .build
	cd .build && $(HIPCC) $(HIPFLAGS) -std=c++20 -I../.aiter --save-temps ../$< -o ../$@

clean:
	rm -rf .build aiter_rmsnorm cases.inc cases.inc.tmp

# Extract the object from the executable that produced the trace.
LLVM_BIN ?= /opt/rocm/llvm/bin
.PHONY: extract
extract:
	mkdir -p .build
	$(LLVM_BIN)/llvm-objcopy --dump-section=.hip_fatbin=.build/bundle aiter_rmsnorm .build/executable-copy
	target=$$($(LLVM_BIN)/clang-offload-bundler --list --type=o --input=.build/bundle | grep 'amdgcn.*$(GPUBENCH_ARCH)') && \
	  $(LLVM_BIN)/clang-offload-bundler --unbundle --type=o --targets="$$target" \
	    --input=.build/bundle --output=.build/aiter_rmsnorm.hsaco
	sha256sum aiter_rmsnorm .build/aiter_rmsnorm.hsaco
