GPUBENCH_ARCH ?= gfx942
PLATFORM ?= rocm
HIPCC ?= hipcc
HIPFLAGS ?= -O3 --offload-arch=$(GPUBENCH_ARCH)
ifeq ($(GPUBENCH_ARCH),gfx950)
  override HIPFLAGS += -DGPUBENCH_GFX950
endif

.PHONY: all clean
ifeq ($(PLATFORM),cuda)
all:
	@echo "Skipping ROCm-only hipblaslt_gemm"
else
all: hipblaslt_gemm
endif

cases.inc: cases.py params.json ../blas_common/manifest.py
	python3 cases.py --header > $@.tmp && mv $@.tmp $@

hipblaslt_gemm: hipblaslt_gemm.hip cases.h cases.inc ../blas_common/input.h ../../common_hip/bench_timing.h ../../common_hip/bench_warmup.h ../../common_hip/hip_cuda_compat.h
	$(HIPCC) $(HIPFLAGS) -std=c++17 $< -lhipblaslt -o $@

clean:
	rm -f hipblaslt_gemm cases.inc cases.inc.tmp
