PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := xcd_line_handoff
HSACOS := $(TARGET).hsaco $(TARGET)_diag.hsaco
BLOCK := xcd_block_handoff.hsaco xcd_block_handoff_diag.hsaco
BLOBS := $(HSACOS:.hsaco=_blob.o) $(BLOCK:.hsaco=_blob.o)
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
$(HSACOS): $(TARGET).S
$(BLOCK): xcd_block_handoff.S
$(HSACOS) $(BLOCK): %.hsaco:
	$(AMDGPU_CC) -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx942 $(FLAGS) -c $< -o $*.o
	$(AMDGPU_LD) -shared $*.o -o $@

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip block_handoff.h $(BLOBS) $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++14 --offload-arch=gfx942 $< $(BLOBS:%=-Wl,%) -o $@
check-isa: $(HSACOS) $(BLOCK)
	python3 ../../../tests/xcd_line_handoff_isa.py $(ROCM_LLVM)/llvm-objdump $(HSACOS) $(BLOCK)
else
all $(TARGET) check-isa:
	@echo "$(TARGET) requires gfx942 ROCm"
endif

clean:
	$(RM) $(TARGET) $(HSACOS:.hsaco=.o) $(BLOCK:.hsaco=.o) $(HSACOS) $(BLOCK) $(BLOBS)
