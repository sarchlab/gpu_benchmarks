# Makefile for tier1/tensor_throughput/cuda — Tensor-core MMA benchmark (native CUDA)
#
# Usage:
#   make                       # build for the GPU in this machine (-arch=native)
#   make CUDA_ARCH=sm_80       # A100
#   make CUDA_ARCH=sm_90       # H100
#   make clean
#
# -arch=native needs CUDA >= 11.5 and a visible GPU at build time; pass an
# explicit CUDA_ARCH when building on a machine without one.

TARGET    := tensor_throughput
SRC       := tensor_throughput.cu
NVCC      ?= nvcc
CUDA_ARCH ?= native

# The wgmma instructions exist only for the architecture-specific target sm_90a,
# so an H100 (compute capability 9.0) never builds for plain sm_90.
ARCH := $(CUDA_ARCH)
ifeq ($(CUDA_ARCH),native)
  ifeq ($(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1),9.0)
    ARCH := sm_90a
  endif
endif
ifeq ($(CUDA_ARCH),sm_90)
  ARCH := sm_90a
endif

CFLAGS    := -O3 -std=c++14 -arch=$(ARCH)

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
.PHONY: all clean

all: $(TARGET)

COMMON := ../../../common_cuda/bench_timing.h ../../../common_cuda/bench_warmup.h

$(TARGET): $(SRC) $(COMMON)
	$(NVCC) $(CFLAGS) $< -o $@

clean:
	rm -f $(TARGET)
