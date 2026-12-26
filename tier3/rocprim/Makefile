GPUBENCH_ARCH ?= gfx942
PLATFORM ?= rocm
HIPCC ?= hipcc
HIPFLAGS ?= -O3 --offload-arch=$(GPUBENCH_ARCH)

.PHONY: all clean extract
ifeq ($(PLATFORM),cuda)
all:
	@echo "Skipping ROCm-only rocprim"
else
all: rocprim
endif

cases.inc: cases.py params.json ../blas_common/manifest.py
	python3 cases.py --header > $@.tmp && mv $@.tmp $@

rocprim: rocprim.hip cases.h cases.inc ../../common_hip/bench_timing.h ../../common_hip/bench_warmup.h ../../common_hip/hip_cuda_compat.h
	$(HIPCC) $(HIPFLAGS) -std=c++17 $< -o $@

LLVM_BIN ?= /opt/rocm/llvm/bin
extract:
	mkdir -p .build
	$(LLVM_BIN)/llvm-objcopy --dump-section=.hip_fatbin=.build/bundle rocprim .build/executable-copy
	target=$$($(LLVM_BIN)/clang-offload-bundler --list --type=o --input=.build/bundle | grep 'amdgcn.*$(GPUBENCH_ARCH)') && \
	  $(LLVM_BIN)/clang-offload-bundler --unbundle --type=o --targets="$$target" \
	    --input=.build/bundle --output=.build/rocprim.hsaco
	sha256sum rocprim .build/rocprim.hsaco

clean:
	rm -rf .build rocprim cases.inc cases.inc.tmp
