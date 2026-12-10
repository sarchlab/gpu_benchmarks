PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm),rocm,cuda)
endif

TARGET := instruction_pointer_chase
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET).S: generate_kernels.py params.json
	python3 $^ $@

case_parameters.h: generate_kernels.py params.json
	python3 $^ $@ --header

$(TARGET).o: $(TARGET).S
	$(ROCM_LLVM)/clang -x assembler --target=amdgcn-amd-amdhsa -mcpu=gfx942 -c $< -o $@

$(TARGET).hsaco: $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $< -o $@

$(TARGET)_blob.o: $(TARGET).hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(TARGET)_blob.o case_parameters.h $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=gfx942 $< -Wl,$(TARGET)_blob.o -o $@

check-isa: $(TARGET).hsaco
	python3 ../../../tests/instruction_pointer_chase_isa.py $(ROCM_LLVM)/llvm-objdump $< params.json
else
all:
	@echo "$(TARGET) requires ROCm and gfx942"
endif

clean:
	$(RM) $(TARGET) $(TARGET).S $(TARGET).o $(TARGET).hsaco $(TARGET)_blob.o case_parameters.h
