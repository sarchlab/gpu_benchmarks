TARGET := l2_overlap
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm),rocm,cuda)
endif

.PHONY: all clean
ifeq ($(PLATFORM),rocm)
all: $(TARGET)
$(TARGET): l2_overlap.hip layout.h ../../../common_hip/bench_timing.h ../../../common_hip/bench_warmup.h ../../../common_hip/hip_cuda_compat.h
	hipcc -O3 -std=c++14 --offload-arch=gfx942 $< -o $@
else
all $(TARGET):
	@echo "l2_overlap requires gfx942; skipping for PLATFORM=$(PLATFORM)"
endif
clean:
	rm -f $(TARGET)
