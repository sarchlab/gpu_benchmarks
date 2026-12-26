GPUBENCH_ARCH ?= gfx942
PLATFORM ?= rocm
HIPCC ?= hipcc
HIPFLAGS ?= -O3 --offload-arch=$(GPUBENCH_ARCH)

.PHONY: all clean
ifeq ($(PLATFORM),cuda)
all:
	@echo "Skipping ROCm-only rocsparse"
else
all: rocsparse
endif

cases.inc: cases.py params.json ../blas_common/manifest.py
	python3 cases.py --header > $@.tmp && mv $@.tmp $@

rocsparse: rocsparse.hip cases.h cases.inc ../blas_common/input.h ../../common_hip/bench_timing.h ../../common_hip/bench_warmup.h ../../common_hip/hip_cuda_compat.h
	$(HIPCC) $(HIPFLAGS) -std=c++17 $< -lrocsparse -o $@

clean:
	rm -f rocsparse cases.inc cases.inc.tmp
