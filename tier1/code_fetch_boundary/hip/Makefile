PLATFORM ?= auto
ROCM_PATH ?= /opt/rocm
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard $(HIPCC)),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := code_fetch_boundary
COMMON := ../../../common_hip

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

# The host executable embeds this intermediate, so a missing standalone copy
# does not invalidate an otherwise up-to-date executable. check-isa requests it.
.SECONDARY: kernels.hsaco
kernels.hsaco: kernels.S instruction_counts.h
	$(ROCM_LLVM)/clang -x assembler-with-cpp --target=amdgcn-amd-amdhsa -mcpu=gfx942 -c $< -o kernels.o
	$(ROCM_LLVM)/ld.lld -shared kernels.o -o $@

check-isa: kernels.hsaco
	python3 ../../../tests/code_fetch_boundary_isa.py $< $(ROCM_LLVM)

$(TARGET): $(TARGET).hip instruction_counts.h kernels.hsaco $(COMMON)/gfx942_fetch_host.h $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	ld -r -b binary -z noexecstack kernels.hsaco -o kernels_blob.o
	$(HIPCC) -O3 -std=c++14 --offload-arch=gfx942 $< -Wl,kernels_blob.o -o $@
else
all:
	@echo "$(TARGET) uses gfx942 assembly; skipping for $(PLATFORM)"
endif

clean:
	$(RM) $(TARGET) kernels.o kernels_blob.o kernels.hsaco
