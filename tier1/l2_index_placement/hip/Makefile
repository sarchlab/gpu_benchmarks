GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm),rocm,cuda)
endif
TARGET := l2_index_placement
PROBE := ../../l2_index_probe/hip
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HSACOS := l2_index_probe.hsaco l2_index_scout.hsaco
BLOBS := $(HSACOS:.hsaco=_blob.o)

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)
l2_index_scout.hsaco: FLAGS := -Dl2_index_probe=l2_index_scout
$(HSACOS): %.hsaco: $(PROBE)/l2_index_probe.S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) $(FLAGS) -c $< -o $*.o
	$(ROCM_LLVM)/ld.lld -shared $*.o -o $@

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip placement.h $(PROBE)/ring.h $(BLOBS) $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $< $(BLOBS:%=-Wl,%) -o $@

check-isa: $(HSACOS)
	python3 ../../../tests/l2_index_probe_isa.py $(ROCM_LLVM)/llvm-objdump l2_index_probe.hsaco
	python3 ../../../tests/l2_index_probe_isa.py $(ROCM_LLVM)/llvm-objdump l2_index_scout.hsaco l2_index_scout
else
all:
	@echo "$(TARGET) requires ROCm and gfx942 or gfx950"
endif
clean:
	$(RM) $(TARGET) $(HSACOS:.hsaco=.o) $(HSACOS) $(BLOBS)
