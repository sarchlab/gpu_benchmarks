GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm),rocm,cuda)
endif

TARGET := instruction_fetch_layout
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HSACOS := $(TARGET).hsaco
BLOBS := $(TARGET)_blob.o
GENERATED_INPUTS := $(TARGET).o

.PHONY: all clean check-isa
ifeq ($(PLATFORM)-$(GPUBENCH_ARCH),rocm-gfx942)
all: $(TARGET)

$(GENERATED_INPUTS): $(TARGET).S gemm_setup.inc
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx942 -c $< -o $@

$(HSACOS): $(GENERATED_INPUTS)
	$(ROCM_LLVM)/ld.lld -shared $< -o $@

$(BLOBS): $(HSACOS)
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(BLOBS) $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++17 --offload-arch=gfx942 $< -Wl,$(BLOBS) -o $@

check-isa: $(HSACOS)
	GPUBENCH_LLVM=$(ROCM_LLVM) python3 ../../../tests/instruction_fetch_layout_isa.py $< params.json
else
all $(TARGET) check-isa:
	@echo "$(TARGET) requires ROCm and gfx942"
endif

clean:
	$(RM) $(TARGET) $(HSACOS) $(BLOBS) $(GENERATED_INPUTS)
