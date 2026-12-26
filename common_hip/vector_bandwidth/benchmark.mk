GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif
COMMON := ../../../common_hip
SHARED := $(COMMON)/vector_bandwidth
ROCM_PATH ?= /opt/rocm
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
HIPCC ?= $(ROCM_PATH)/bin/hipcc

WIDTHS := x1 x2 x3 x4 2x4
BURSTS := k0 k1 k4 k8 k16 k32
ifeq ($(TARGET),wide_memory)
  FAMILY := wide
  VARIANTS := $(WIDTHS)
else
  FAMILY := sustained
  VARIANTS := $(BURSTS)
endif
HSACOS := $(foreach op,read write,$(foreach v,$(VARIANTS),$(FAMILY)_$(op)_$(v).hsaco))
HOST_BINARIES := $(TARGET).bin
define build_object
$(FAMILY)_$(1)_$(2).hsaco: $(TARGET).S $(SHARED)/kernel_metadata.inc
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) \
	  -DSYMBOL=$(FAMILY)_$(1)_$(2) $(if $(filter wide,$(FAMILY)),-DWIDTH=$(if $(filter 2x4,$(2)),8,$(patsubst x%,%,$(2))),-DBURST=$(patsubst k%,%,$(2))) \
	  $(if $(filter write,$(1)),-DSTORE) -c $$< -o $$(@:.hsaco=.o)
	$(ROCM_LLVM)/ld.lld -shared $$(@:.hsaco=.o) -o $$@
endef

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)
$(foreach op,read write,$(foreach v,$(VARIANTS),$(eval $(call build_object,$(op),$(v)))))
$(TARGET): $(SHARED)/trace.py $(HOST_BINARIES) $(HSACOS)
	cp $< $@
	chmod +x $@
$(HOST_BINARIES): $(SHARED)/runner.hip $(COMMON)/cdna_arch.h $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++17 --offload-arch=$(GPUBENCH_ARCH) -x hip $< -o $@
check-isa: $(HSACOS)
	python3 ../../../tests/vector_bandwidth_isa.py $(ROCM_LLVM)/llvm-objdump $(HSACOS)
else
all $(TARGET) check-isa:
	@echo "$(TARGET): requires gfx942 or gfx950; skipping PLATFORM=$(PLATFORM)"
endif
clean:
	$(RM) $(TARGET) $(TARGET).bin $(HSACOS) $(HSACOS:.hsaco=.o)
