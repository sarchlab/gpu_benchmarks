GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm),rocm,cuda)
endif
TARGET := h2d_overwrite
SHARED := ../../global_memory_concurrency/hip
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
AMDGPU_CC ?= $(ROCM_LLVM)/clang
AMDGPU_LD ?= $(ROCM_LLVM)/ld.lld
HSACOS := h2d_prepare.hsaco global_memory_read.hsaco
BLOBS := $(HSACOS:.hsaco=_blob.o)

.PHONY: all clean
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

h2d_prepare.hsaco: FLAGS := -DSEEDED_FILL
global_memory_read.hsaco: FLAGS := -DREAD_PATH
$(HSACOS): %.hsaco: $(SHARED)/global_memory.S
	$(AMDGPU_CC) -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) -DKERNEL=$* $(FLAGS) -c $< -o $*.o
	$(AMDGPU_LD) -shared $*.o -o $@

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(SHARED)/layout.h $(BLOBS) $(COMMON)/cdna_arch.h $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $< $(BLOBS:%=-Wl,%) -o $@
else
all:
	@echo "$(TARGET) requires gfx942 or gfx950 ROCm"
endif

clean:
	$(RM) $(TARGET) $(HSACOS:.hsaco=.o) $(HSACOS) $(BLOBS)
