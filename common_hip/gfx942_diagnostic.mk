GPUBENCH_ARCH ?= gfx942
PLATFORM ?= $(if $(wildcard /opt/rocm),rocm,cuda)
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HSACOS := $(TARGET).hsaco
BLOBS := $(TARGET)_blob.o

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)
$(TARGET): $(TARGET).hip $(BLOBS) $(COMMON)/gfx942_diagnostic.h $(COMMON)/cdna_arch.h $(COMMON)/bench_timing.h \
           $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	hipcc -std=c++17 -O3 --offload-arch=$(GPUBENCH_ARCH) $< -Wl,$(BLOBS) -o $@
$(BLOBS): $(HSACOS)
	ld -r -b binary -z noexecstack $< -o $@
$(HSACOS): $(TARGET).S $(COMMON)/gfx942_diagnostic.inc
	$(ROCM_LLVM)/clang -x assembler-with-cpp --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) -c $< -o $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $(TARGET).o -o $@
check-isa: all
	python3 ../../../tests/gfx942_diagnostics_isa.py $(ROCM_LLVM)/llvm-objdump $(HSACOS) params.json
else
all $(TARGET):
	@echo "$(TARGET) requires ROCm and gfx942 or gfx950"
endif
clean:
	$(RM) $(TARGET) $(HSACOS) $(TARGET).o $(BLOBS)
