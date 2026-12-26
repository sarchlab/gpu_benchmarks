GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm),rocm,cuda)
endif

TARGET := dispatch_variants
COMMON := ../../../common_hip
REFERENCE := ../../../tier2/shoc_stencil2d/hip/cpu_reference.h
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HSACOS := $(TARGET).hsaco
BLOBS := $(TARGET)_blob.o

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(HSACOS): $(TARGET).S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) -c $< -o $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $(TARGET).o -o $@

$(BLOBS): $(HSACOS)
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(BLOBS) $(REFERENCE) $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $< -Wl,$(BLOBS) -o $@

check-isa: $(HSACOS)
	python3 ../../../tests/dispatch_variants_isa.py $<
else
all $(TARGET) check-isa:
	@echo "$(TARGET) requires ROCm and gfx942 or gfx950"
endif

clean:
	$(RM) $(TARGET) $(TARGET).o $(HSACOS) $(BLOBS)
