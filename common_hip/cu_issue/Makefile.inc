GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

COMMON := ../../../common_hip
SUITE := $(COMMON)/cu_issue
ROCM_PATH ?= /opt/rocm
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HIPCC ?= $(ROCM_PATH)/bin/hipcc
HSACOS := $(TARGET).hsaco
BLOBS := $(HSACOS:.hsaco=_blob.o)
.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(HSACOS): $(SUITE)/build_asm.py $(SUITE)/kernels.S params.json
	python3 $(SUITE)/build_asm.py params.json >$(TARGET)_generated.s
	$(ROCM_LLVM)/clang -x assembler -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) -c $(TARGET)_generated.s -o $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $(TARGET).o -o $@

$(BLOBS): $(HSACOS)
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(SUITE)/runner.hip $(SUITE)/layout.h $(BLOBS) $(COMMON)/cdna_arch.h $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) -DFAMILY='"$(TARGET)"' -DBLOB=_binary_$(TARGET)_hsaco_start $< -Wl,$(BLOBS) -o $@

check-isa: $(HSACOS)
	python3 ../../../tests/cu_issue_isa.py $(ROCM_LLVM)/llvm-objdump params.json $<
else
all $(TARGET) check-isa:
	@echo "$(TARGET) requires gfx942 ROCm"
endif

clean:
	$(RM) $(TARGET) $(HSACOS) $(TARGET).o $(BLOBS) $(TARGET)_generated.s
