GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := global_memory_concurrency
OPERATIONS := read write control_read control_write
HSACOS := $(addsuffix .hsaco,$(addprefix global_memory_,$(OPERATIONS)))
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

global_memory_read.hsaco: FLAGS := -DREAD_PATH
global_memory_control_read.hsaco: FLAGS := -DREAD_PATH -DCONTROL
global_memory_control_write.hsaco: FLAGS := -DCONTROL
$(HSACOS): %.hsaco: global_memory.S
	$(AMDGPU_CC) -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) -DKERNEL=$* $(FLAGS) -c $< -o $*.o
	$(AMDGPU_LD) -shared $*.o -o $@

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip layout.h $(BLOBS) $(COMMON)/cdna_arch.h $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $< $(BLOBS:%=-Wl,%) -o $@
check-isa: $(HSACOS)
	python3 ../../../tests/global_memory_concurrency_isa.py $(ROCM_LLVM)/llvm-objdump $(HSACOS)
else
all $(TARGET) check-isa:
	@echo "$(TARGET) requires gfx942 or gfx950 ROCm"
endif

clean:
	$(RM) $(TARGET) $(HSACOS:.hsaco=.o) $(HSACOS) $(BLOBS)
