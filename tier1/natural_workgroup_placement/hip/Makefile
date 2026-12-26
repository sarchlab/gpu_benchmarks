GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

TARGET := natural_workgroup_placement
COMMON := ../../../common_hip
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
FLAGS := -O3 --offload-arch=$(GPUBENCH_ARCH) -I$(COMMON)
HEADERS := $(COMMON)/bench_timing.h $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h

.PHONY: all clean
ifeq ($(PLATFORM),rocm)
all: $(TARGET)
$(TARGET): $(TARGET).hip $(HEADERS)
	$(HIPCC) $(FLAGS) $< -o $@
$(TARGET).hsaco: $(TARGET).hip $(HEADERS)
	$(HIPCC) $(FLAGS) --genco --no-gpu-bundle-output $< -o $@
else
all:
	@echo "$(TARGET) requires gfx942 or gfx950; nothing to build for PLATFORM=$(PLATFORM)"
endif

clean:
	$(RM) $(TARGET) $(TARGET).hsaco
