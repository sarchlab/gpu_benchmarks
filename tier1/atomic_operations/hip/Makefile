# Makefile for tier1/atomic_operations — Atomic throughput benchmark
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
TARGET := atomic_operations

ifeq ($(PLATFORM),cuda)
  CC     := nvcc
  SRC    := atomic_operations.hip
  CUDA_ARCH ?= native
  CFLAGS := -O3 -std=c++14 -arch=$(CUDA_ARCH) -x cu

else ifeq ($(PLATFORM),rocm)
  ROCM_PATH ?= /opt/rocm
  ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
  CC     := $(ROCM_PATH)/bin/hipcc
  HSACOS := $(TARGET).hsaco
  BLOBS := $(TARGET)_blob.o
  ROCM_DEPS := $(HSACOS) $(BLOBS) atomic_sweep.h
  ROCM_FLAGS := -DATOMIC_GFX942 --offload-arch=gfx942 -Wl,$(TARGET)_blob.o
  SRC    := atomic_operations.hip
  CFLAGS := -O3 -std=c++14

else
  $(error Unknown PLATFORM=$(PLATFORM). Use cuda or rocm.)
endif

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC) $(ROCM_DEPS) atomic_reference.h ../../../common_hip/bench_timing.h ../../../common_hip/bench_warmup.h ../../../common_hip/hip_cuda_compat.h
	$(CC) $(CFLAGS) $< $(ROCM_FLAGS) -o $@

ifeq ($(PLATFORM),rocm)
$(TARGET).hsaco: $(TARGET).S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx942 -c $< -o $(TARGET).o
	$(ROCM_LLVM)/ld.lld -shared $(TARGET).o -o $@

$(TARGET)_blob.o: $(TARGET).hsaco
	ld -r -b binary -z noexecstack $< -o $@

.PHONY: check-isa
check-isa: $(TARGET)
	python3 ../../../tests/atomic_isa.py $(ROCM_LLVM) $(TARGET).hsaco $(TARGET)
endif

clean:
	$(RM) $(TARGET) $(TARGET).o $(TARGET).hsaco $(TARGET)_blob.o
