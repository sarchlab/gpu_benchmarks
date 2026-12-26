GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm),rocm,cuda)
endif

TARGET := instruction_pointer_chase
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HSACOS := $(TARGET).hsaco
BLOBS := $(TARGET)_blob.o
GENERATED_INPUTS := $(TARGET).S $(TARGET).o case_parameters.h

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET).S: generate_kernels.py params.json
	python3 $^ $@

case_parameters.h: generate_kernels.py params.json
	python3 $^ $@ --header

$(TARGET).o: $(TARGET).S
	$(ROCM_LLVM)/clang -x assembler --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) -c $< -o $@

$(HSACOS): $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $< -o $@

$(BLOBS): $(HSACOS)
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(BLOBS) case_parameters.h chase_runner.h $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $< -Wl,$(BLOBS) -o $@

check-isa: $(HSACOS)
	python3 ../../../tests/instruction_pointer_chase_isa.py $(ROCM_LLVM)/llvm-objdump $< params.json
else
all:
	@echo "$(TARGET) requires ROCm and gfx942 or gfx950"
endif

clean:
	$(RM) $(TARGET) $(HSACOS) $(BLOBS) $(GENERATED_INPUTS)
