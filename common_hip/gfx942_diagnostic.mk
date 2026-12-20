PLATFORM ?= $(if $(wildcard /opt/rocm),rocm,cuda)
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)
$(TARGET): $(TARGET).hip $(TARGET)_blob.o $(COMMON)/gfx942_diagnostic.h $(COMMON)/bench_timing.h \
           $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	hipcc -std=c++17 -O3 --offload-arch=gfx942 $< -Wl,$(TARGET)_blob.o -o $@
$(TARGET)_blob.o: $(TARGET).hsaco
	ld -r -b binary -z noexecstack $< -o $@
$(TARGET).hsaco: $(TARGET).S $(COMMON)/gfx942_diagnostic.inc
	$(ROCM_LLVM)/clang -x assembler-with-cpp --target=amdgcn-amd-amdhsa -mcpu=gfx942 -c $< -o $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $(TARGET).o -o $@
check-isa: all
	python3 ../../../tests/gfx942_diagnostics_isa.py $(ROCM_LLVM)/llvm-objdump $(TARGET).hsaco params.json
else
all $(TARGET):
	@echo "$(TARGET) requires ROCm and gfx942"
endif
clean:
	$(RM) $(TARGET) $(TARGET).hsaco $(TARGET).o $(TARGET)_blob.o
