GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := strided_read
COMMON := ../../../common_hip
HSACOS := $(addprefix $(TARGET),.hsaco _nt.hsaco _buffer.hsaco _buffer_nt.hsaco _page.hsaco _page_nt.hsaco)
HSACOS += $(TARGET)_tile.hsaco $(TARGET)_tile_interleave.hsaco
BLOBS := $(HSACOS:.hsaco=_blob.o)
ROCM_PATH ?= /opt/rocm
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HIPCC ?= hipcc

.PHONY: all clean
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(TARGET)_nt.hsaco $(TARGET)_buffer_nt.hsaco $(TARGET)_page_nt.hsaco: POLICY := -DNON_TEMPORAL
$(TARGET)_buffer.hsaco $(TARGET)_buffer_nt.hsaco: ADDRESSING := -DBUFFER_LOAD

$(TARGET)_page.hsaco $(TARGET)_page_nt.hsaco: ADDRESSING := -DPAGE_LOAD

$(TARGET)_tile.hsaco: ADDRESSING := -DTILE
$(TARGET)_tile_interleave.hsaco: ADDRESSING := -DTILE -DTILE_INTERLEAVE
$(HSACOS): $(TARGET).S $(COMMON)/strided_tile.inc
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) $(POLICY) $(ADDRESSING) -c $< -o $(@:.hsaco=.o)
	$(ROCM_LLVM)/ld.lld -shared $(@:.hsaco=.o) -o $@

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

# Include the standalone objects as well so a missing object is rebuilt even
# when the previously embedded blob and executable are still present.
$(TARGET): $(TARGET).hip buffer_layout.h $(HSACOS) $(BLOBS) $(COMMON)/strided_lines.h $(COMMON)/strided_page.h $(COMMON)/strided_tile.h $(COMMON)/cdna_arch.h $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++14 $(TARGET).hip $(BLOBS:%=-Wl,%) -o $@
else
all $(TARGET):
	@echo "$(TARGET): gfx942 assembly, ROCm only; nothing to build for PLATFORM=$(PLATFORM)"
endif

clean:
	$(RM) $(TARGET) $(HSACOS:.hsaco=.o) $(HSACOS) $(BLOBS)
