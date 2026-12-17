# Makefile for tier1/memory_level_bandwidth/cuda — microbenchmark (native CUDA)
#
# Usage:
#   make                       # build for the GPU in this machine (-arch=native)
#   make CUDA_ARCH=sm_80       # A100
#   make CUDA_ARCH=sm_90       # H100
#   make clean
#
# -arch=native needs CUDA >= 11.5 and a visible GPU at build time; pass an
# explicit CUDA_ARCH when building on a machine without one.

TARGET    := memory_level_bandwidth
SRC       := memory_level_bandwidth.cu
NVCC      ?= nvcc
CUDA_ARCH ?= native
CFLAGS    := -O3 -std=c++14 -arch=$(CUDA_ARCH)

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
.PHONY: all clean

all: $(TARGET)

COMMON := ../../../common_cuda/bench_timing.h ../../../common_cuda/bench_warmup.h ../../../common_cuda/micro.h

$(TARGET): $(SRC) $(COMMON)
	$(NVCC) $(CFLAGS) $< -o $@

clean:
	rm -f $(TARGET)
