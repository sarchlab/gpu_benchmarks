GPUBENCH_ARCH ?= gfx942
PLATFORM ?= rocm
HIPCC ?= hipcc
HIPFLAGS ?= -O3 --offload-arch=$(GPUBENCH_ARCH)
ifeq ($(GPUBENCH_ARCH),gfx950)
  override HIPFLAGS += -DGPUBENCH_GFX950
endif
COMMON := ../aiter_common
SRC := ../.aiter-cache
.PHONY: all clean sources extract
ifeq ($(PLATFORM),cuda)
all:
	@echo "Skipping ROCm-only $(TARGET)"
else
all: $(TARGET)
endif

sources:
	python3 $(COMMON)/fetch.py

cases.inc: params.json $(COMMON)/cases.py
	python3 $(COMMON)/cases.py --header > $@.tmp && mv $@.tmp $@

$(TARGET): $(TARGET).hip cases.inc sources $(COMMON)/bench.h $(COMMON)/routing_quant_ref.h ../../common_hip/bench_timing.h ../../common_hip/bench_warmup.h ../../common_hip/hip_cuda_compat.h
	$(HIPCC) $(HIPFLAGS) -std=c++20 -DENABLE_CK=0 -I. -I$(SRC)/include -I$(SRC)/kernels $< -o $@

# Keep the profiled executable intact. Only read its device bundle.
LLVM_BIN ?= /opt/rocm/llvm/bin
extract:
	mkdir -p .build
	$(LLVM_BIN)/llvm-objcopy --dump-section=.hip_fatbin=.build/bundle $(TARGET) .build/executable-copy
	target=$$($(LLVM_BIN)/clang-offload-bundler --list --type=o --input=.build/bundle | grep 'amdgcn.*$(GPUBENCH_ARCH)') && \
	  $(LLVM_BIN)/clang-offload-bundler --unbundle --type=o --targets="$$target" \
	    --input=.build/bundle --output=.build/$(TARGET).hsaco
	sha256sum $(TARGET) .build/$(TARGET).hsaco

clean:
	rm -rf .build $(TARGET) cases.inc cases.inc.tmp
