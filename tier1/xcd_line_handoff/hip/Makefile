GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := xcd_line_handoff
LINE := $(TARGET).hsaco $(TARGET)_diag.hsaco
BLOCK := xcd_block_handoff.hsaco xcd_block_handoff_diag.hsaco
HSACOS := $(LINE) $(BLOCK)
BLOBS := $(HSACOS:.hsaco=_blob.o)
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
AMDGPU_CC ?= $(ROCM_LLVM)/clang
AMDGPU_LD ?= $(ROCM_LLVM)/ld.lld
COMMON := ../../../common_hip

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET)_diag.hsaco xcd_block_handoff_diag.hsaco: FLAGS := -DDIAGNOSTIC
$(LINE): $(TARGET).S
$(BLOCK): xcd_block_handoff.S
$(HSACOS): %.hsaco:
	$(AMDGPU_CC) -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) $(FLAGS) -c $< -o $*.o
	$(AMDGPU_LD) -shared $*.o -o $@

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip block_handoff.h $(BLOBS) $(COMMON)/cdna_arch.h $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $< $(BLOBS:%=-Wl,%) -o $@
check-isa: $(HSACOS)
	python3 ../../../tests/xcd_line_handoff_isa.py $(ROCM_LLVM)/llvm-objdump $(HSACOS)
else
all $(TARGET) check-isa:
	@echo "$(TARGET) requires gfx942 or gfx950 ROCm"
endif

clean:
	$(RM) $(TARGET) $(HSACOS:.hsaco=.o) $(HSACOS) $(BLOBS)
