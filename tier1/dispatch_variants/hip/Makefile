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

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET).hsaco: $(TARGET).S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx942 -c $< -o $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $(TARGET).o -o $@

$(TARGET)_blob.o: $(TARGET).hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(TARGET)_blob.o $(REFERENCE) $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=gfx942 $< -Wl,$(TARGET)_blob.o -o $@

check-isa: $(TARGET).hsaco
	python3 ../../../tests/dispatch_variants_isa.py $<
else
all $(TARGET) check-isa:
	@echo "$(TARGET) requires ROCm and gfx942"
endif

clean:
	$(RM) $(TARGET) $(TARGET).o $(TARGET).hsaco $(TARGET)_blob.o
