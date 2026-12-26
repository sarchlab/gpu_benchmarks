GPUBENCH_ARCH ?= gfx942
# The timed kernel is hand-written gfx942 assembly, so this benchmark builds
# on AMD ROCm only. PLATFORM=cuda builds nothing.

PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := strided_write
COMMON := ../../../common_hip
# Temporal and non-temporal code objects, also the files a simulator loads.
HSACOS := strided_write.hsaco strided_write_nt.hsaco
HSACOS += $(TARGET)_tile.hsaco $(TARGET)_tile_interleave.hsaco
BLOBS := $(HSACOS:.hsaco=_blob.o)
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET)_nt.hsaco: POLICY := -DNON_TEMPORAL

$(TARGET)_tile.hsaco: ADDRESSING := -DTILE
$(TARGET)_tile_interleave.hsaco: ADDRESSING := -DTILE -DTILE_INTERLEAVE
$(HSACOS): $(TARGET).S $(COMMON)/strided_tile.inc
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) $(POLICY) $(ADDRESSING) -c $< -o $(@:.hsaco=.o)
	$(ROCM_LLVM)/ld.lld -shared $(@:.hsaco=.o) -o $@

# Each blob embeds its code object, so a deleted code object is rebuilt, and
# the executable relinked, even when the blob and the executable still exist.
%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

# hipcc treats every input file as HIP source, so the blobs go to the linker.
$(TARGET): $(TARGET).hip store_layout.h $(BLOBS) $(COMMON)/strided_lines.h $(COMMON)/strided_page.h $(COMMON)/strided_tile.h $(COMMON)/cdna_arch.h $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH) $(TARGET).hip $(BLOBS:%=-Wl,%) -o $@

check-isa: $(HSACOS) $(TARGET)
	python3 ../../../tests/strided_write_isa.py $(ROCM_LLVM) $(TARGET).hsaco $(TARGET)_nt.hsaco $(TARGET)
else
all $(TARGET) check-isa:
	@echo "$(TARGET): gfx942 assembly, ROCm only; nothing to build for PLATFORM=$(PLATFORM)"
endif

clean:
	$(RM) $(TARGET) $(HSACOS:.hsaco=.o) $(HSACOS) $(BLOBS)
