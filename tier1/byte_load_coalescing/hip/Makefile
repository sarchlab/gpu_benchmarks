PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := byte_load_coalescing
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HIPCC ?= hipcc

.PHONY: all clean
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET).hsaco: $(TARGET).S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx942 -c $< -o $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $(TARGET).o -o $@

# Keep the same loadable file for simulator runs and embed its bytes in the
# native executable. A linked executable is self-contained.
.SECONDARY: $(TARGET).hsaco
$(TARGET): $(TARGET).hip $(TARGET).hsaco $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	ld -r -b binary -z noexecstack $(TARGET).hsaco -o $(TARGET)_blob.o
	$(HIPCC) -O3 -std=c++14 $(TARGET).hip -Wl,$(TARGET)_blob.o -o $@
else
all $(TARGET):
	@echo "$(TARGET): gfx942 assembly, ROCm only; nothing to build for PLATFORM=$(PLATFORM)"
endif

clean:
	$(RM) $(TARGET) $(TARGET).o $(TARGET).hsaco $(TARGET)_blob.o
