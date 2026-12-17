# Makefile for tier3/cublas_batched_gemm — Batched FP32 GEMM via cuBLAS / rocBLAS
#
# Supported platforms:
#   PLATFORM=cuda   — NVIDIA CUDA  (default on Linux without ROCm)
#   PLATFORM=rocm   — AMD ROCm/HIP (default when /opt/rocm exists)
#
# Usage:
#   make                   # auto-detect platform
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
TARGET := cublas_batched_gemm

ifeq ($(PLATFORM),cuda)
  CC     := nvcc
  SRC    := cublas_batched_gemm.cu
  CUDA_ARCH ?= native
  CFLAGS := -O3 -std=c++14 -arch=$(CUDA_ARCH)
  LIBS   := -lcublas

else ifeq ($(PLATFORM),rocm)
  CC     := hipcc
  SRC    := cublas_batched_gemm.hip
  CFLAGS := -O3 -std=c++14 -DUSE_ROCBLAS
  LIBS   := -lrocblas

else
  $(error Unknown PLATFORM=$(PLATFORM). Use cuda or rocm.)
endif

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC) ../../common_cuda/bench_timing.h ../../common_cuda/bench_warmup.h
	$(CC) $(CFLAGS) $< $(LIBS) -o $@

clean:
	rm -f $(TARGET)
