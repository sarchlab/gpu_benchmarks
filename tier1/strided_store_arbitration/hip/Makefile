GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := strided_store_arbitration
COMMON := ../../../common_hip
HSACOS := $(TARGET).hsaco
BLOBS := $(HSACOS:.hsaco=_blob.o)
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(HSACOS): $(TARGET).S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) -c $< -o $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $(TARGET).o -o $@

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip layout.h $(BLOBS) $(COMMON)/cdna_arch.h $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $< $(BLOBS:%=-Wl,%) -o $@

check-isa: $(HSACOS) $(TARGET)
	python3 ../../../tests/strided_write_isa.py --arbitration $(ROCM_LLVM) $(HSACOS) $(TARGET)
else
all $(TARGET) check-isa:
	@echo "$(TARGET): gfx942 assembly, ROCm only; nothing to build for PLATFORM=$(PLATFORM)"
endif

clean:
	$(RM) $(TARGET) $(HSACOS:.hsaco=.o) $(HSACOS) $(BLOBS)
