GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm/bin/hipcc),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := pointer_chasing_vector
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET): $(TARGET).hip $(wildcard ../../../common_hip/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $< -o $@

check-isa: $(TARGET)
	python3 ../../../tests/pointer_chasing_vector_isa.py $(ROCM_LLVM) $(TARGET) $(LEGACY_BINARY)
else
all:
	@echo "pointer_chasing_vector requires ROCm and gfx942 or gfx950"
endif

clean:
	rm -f $(TARGET)
