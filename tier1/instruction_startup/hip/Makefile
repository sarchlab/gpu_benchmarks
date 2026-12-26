GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm),rocm,cuda)
endif

TARGET := instruction_startup
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HSACOS := $(TARGET).hsaco
BLOBS := $(TARGET)_blob.o
GENERATED_INPUTS := $(TARGET).o

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET).o: $(TARGET).S
	$(ROCM_LLVM)/clang -x assembler --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) -c $< -o $@

$(HSACOS): $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $< -o $@

$(BLOBS): $(HSACOS)
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(BLOBS) $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $< -Wl,$(BLOBS) -o $@

check-isa: $(HSACOS)
	python3 ../../../tests/instruction_startup_controls_isa.py $(ROCM_LLVM)/llvm-objdump $< params.json
else
all:
	@echo "$(TARGET) requires ROCm and gfx942 or gfx950"
endif

clean:
	$(RM) $(TARGET) $(HSACOS) $(BLOBS) $(GENERATED_INPUTS)
