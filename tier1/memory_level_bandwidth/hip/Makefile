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
KERNELS := $(foreach op,read write,$(foreach k,$(BURSTS),$(TARGET)_$(op)_k$(k)))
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
$(TARGET)_$(1)_k$(2).hsaco: $(TARGET).S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx942 \
	  -DKERNEL=$(TARGET)_$(1)_k$(2) -DBURST=$(2) -DLOG2_BURST=$(call log2,$(2)) \
	  -DVGPRS=$(call vgprs,$(1),$(2)) $(if $(filter write,$(1)),-DSTORE) -c $$< -o $$(@:.hsaco=.o)
	$(ROCM_LLVM)/ld.lld -shared $$(@:.hsaco=.o) -o $$@
endef
$(foreach op,read write,$(foreach k,$(BURSTS),$(eval $(call build_object,$(op),$(k)))))

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(BLOBS) $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h
	$(HIPCC) -O3 -std=c++17 --offload-arch=gfx942 $< $(BLOBS:%=-Wl,%) -o $@
check-isa: $(HSACOS)
	python3 ../../../tests/memory_level_bandwidth_isa.py $(ROCM_LLVM)/llvm-objdump $(HSACOS)
else
all $(TARGET) check-isa:
	@echo "$(TARGET): requires gfx942; skipping PLATFORM=$(PLATFORM)"
endif

clean:
	$(RM) $(TARGET) $(HSACOS) $(HSACOS:.hsaco=.o) $(BLOBS)
