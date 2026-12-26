GPUBENCH_ARCH ?= gfx942
# Makefile for empty_kernel launch-overhead microbenchmark
#
# Measures kernel launch / dispatch / grid-scheduling overhead (empty kernel)
# across grid geometry (num_blocks x block_size).
#
# Supported platforms:
#   PLATFORM=cuda   — NVIDIA CUDA (default on Linux without ROCm)
#   PLATFORM=rocm   — AMD ROCm/HIP (default when /opt/rocm exists)
#
# Usage:
#   make                        # auto-detect platform
#   make PLATFORM=cuda
#   make PLATFORM=rocm
#   make clean

# ---------------------------------------------------------------------------
# Auto-detect platform
# ---------------------------------------------------------------------------
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

# ---------------------------------------------------------------------------
# Platform-specific settings
# ---------------------------------------------------------------------------
TARGET := empty_kernel

ifeq ($(PLATFORM),cuda)
  CC      := nvcc
  SRC     := empty_kernel.hip
  CUDA_ARCH ?= native
  CFLAGS  := -O3 -std=c++14 -arch=$(CUDA_ARCH) -x cu

else ifeq ($(PLATFORM),rocm)
  CC      := hipcc
  SRC     := empty_kernel.hip
  CFLAGS  := -O3 -std=c++14
  ROCM_PATH ?= /opt/rocm
  ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
  LDLIBS += -L$(ROCM_PATH)/lib -lhsa-runtime64
  AQL_OBJECT := empty_kernel_aql.hsaco
  AQL_HEADER := empty_kernel_aql.h

else
  $(error PLATFORM=$(PLATFORM) not supported by empty_kernel. Use cuda or rocm.)
endif

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
.PHONY: all clean

all: $(TARGET) $(AQL_OBJECT)

$(TARGET): $(SRC) $(AQL_HEADER) ../../../common_hip/bench_timing.h ../../../common_hip/bench_warmup.h ../../../common_hip/hip_cuda_compat.h
	$(CC) $(CFLAGS) $< $(LDLIBS) -o $@

ifeq ($(PLATFORM),rocm)
$(AQL_OBJECT): empty_kernel_aql.c
	$(ROCM_LLVM)/clang --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) -nogpulib -O3 -shared $< -o $@
endif

clean:
	rm -f $(TARGET) $(AQL_OBJECT)
