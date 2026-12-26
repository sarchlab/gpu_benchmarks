GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm),rocm,cuda)
endif
TARGET := sequential_memory_scan
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HSACOS := sequential_scan_read.hsaco sequential_scan_write.hsaco
BLOBS := $(HSACOS:.hsaco=_blob.o)

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)
sequential_scan_write.hsaco: FLAGS := -DWRITE_SCAN
$(HSACOS): %.hsaco: sequential_scan.S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) $(FLAGS) -c $< -o $*.o
	$(ROCM_LLVM)/ld.lld -shared $*.o -o $@

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(BLOBS) $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $< $(BLOBS:%=-Wl,%) -o $@

check-isa: $(HSACOS)
	python3 ../../../tests/sequential_scan_isa.py $(ROCM_LLVM)/llvm-objdump $(HSACOS)
else
all:
	@echo "$(TARGET) requires ROCm and gfx942 or gfx950"
endif
clean:
	$(RM) $(TARGET) $(HSACOS:.hsaco=.o) $(HSACOS) $(BLOBS)
