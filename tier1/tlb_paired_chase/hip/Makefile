PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm/bin/hipcc),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := tlb_paired_chase
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET): $(TARGET).hip paired_chain.h $(wildcard ../../../common_hip/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=gfx942 $< -o $@

check-isa: $(TARGET)
	python3 ../../../tests/cache_latency_vector_isa.py $(ROCM_LLVM) $(TARGET)
else
all:
	@echo "tlb_paired_chase requires ROCm and gfx942"
endif

clean:
	rm -f $(TARGET)
