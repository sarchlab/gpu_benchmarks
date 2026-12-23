TARGET := empty_wave_sequence
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin

PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard $(ROCM_PATH)/bin/hipcc),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET): $(TARGET).hip $(wildcard ../../../common_hip/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=gfx942 $< -o $@

check-isa: $(TARGET)
	python3 ../../../tests/empty_wave_sequence_isa.py $(ROCM_LLVM) $(TARGET)
else
all:
	@echo "empty_wave_sequence requires ROCm and gfx942"

check-isa:
	@echo "check-isa requires PLATFORM=rocm and the gfx942 toolchain" >&2
	@false
endif

clean:
	rm -f $(TARGET)
