GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := memory_level_bandwidth
BURSTS := 8 32
POLICIES := default device_scope
KERNELS := $(foreach op,read write,$(foreach k,$(BURSTS),$(foreach p,$(POLICIES),$(TARGET)_$(op)_k$(k)_$(p))))
HSACOS := $(KERNELS:=.hsaco)
BLOBS := $(KERNELS:=_blob.o)
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
COMMON := ../../../common_hip

log2 = $(if $(filter 8,$(1)),3,5)
# Loads keep one dwordx4 destination per in-flight instruction.
vgprs = $(if $(filter write,$(1)),8,$(shell echo $$((4 + 4 * $(2)))))

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

define build_object
$(TARGET)_$(1)_k$(2)_$(3).hsaco: $(TARGET).S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) \
	  $(if $(filter gfx950,$(GPUBENCH_ARCH)),-DGPUBENCH_GFX950) -DKERNEL=$(TARGET)_$(1)_k$(2)_$(3) -DBURST=$(2) -DLOG2_BURST=$(call log2,$(2)) \
	  -DVGPRS=$(call vgprs,$(1),$(2)) $(if $(filter write,$(1)),-DSTORE) \
	  $(if $(filter device_scope,$(3)),-DDEVICE_SCOPE) -c $$< -o $$(@:.hsaco=.o)
	$(ROCM_LLVM)/ld.lld -shared $$(@:.hsaco=.o) -o $$@
endef
$(foreach op,read write,$(foreach k,$(BURSTS),$(foreach p,$(POLICIES),$(eval $(call build_object,$(op),$(k),$(p))))))

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(BLOBS) $(COMMON)/cdna_arch.h $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++17 --offload-arch=$(GPUBENCH_ARCH) $< $(BLOBS:%=-Wl,%) -o $@
check-isa: $(HSACOS)
	python3 ../../../tests/memory_level_bandwidth_isa.py $(ROCM_LLVM)/llvm-objdump $(ROCM_LLVM)/llvm-readobj $(GPUBENCH_ARCH) $(HSACOS)
else
all $(TARGET) check-isa:
	@echo "$(TARGET): requires gfx942 or gfx950; skipping PLATFORM=$(PLATFORM)"
endif

clean:
	$(RM) $(TARGET) $(HSACOS) $(HSACOS:.hsaco=.o) $(BLOBS)
