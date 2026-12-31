# Tier 1 — Microbenchmarks
# Each benchmark keeps one source tree per platform:
#   <bench>/hip/   original HIP sources (hipcc, or nvcc via hip_cuda_compat.h)
#   <bench>/cuda/  native CUDA port (nvcc)
# PLATFORM=cuda builds every cuda/ tree (falling back to hip/ for a benchmark
# without one); PLATFORM=rocm builds every hip/ tree. This matches the
# variant gpubench selects for each platform.

BENCHMARKS := memory_bandwidth fp32_throughput fp64_throughput fp16_throughput int32_throughput pointer_chasing_scalar code_fetch_latency cache_bandwidth pcie_bandwidth mixbench shared_mem_bandwidth atomic_operations warp_shuffle empty_kernel

# Benchmarks whose hip/ kernels are gfx942 assembly. Those without a cuda/ tree
# build nothing for PLATFORM=cuda.
BENCHMARKS += natural_workgroup_placement pointer_chasing_vector sequential_memory_scan l2_index_probe l2_index_placement cu_loop cu_grid cu_vmem
BENCHMARKS += instruction_pointer_chase instruction_cost loop_wait strided_read strided_write strided_store_arbitration global_memory_concurrency h2d_overwrite grouped_memory_access xcd_line_handoff memory_level_bandwidth
BENCHMARKS += instruction_startup instruction_page_chase dispatch_variants
BENCHMARKS += instruction_fetch_interference memory_return_interference mfma_issue scalar_atomic_service scalar_polling

# Built here for PLATFORM=cuda only.
CUDA_BENCHMARKS := tensor_throughput sustained_memory wide_memory

PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  ifneq ($(wildcard /opt/rocm),)
    override PLATFORM := rocm
  else
    override PLATFORM := cuda
  endif
endif

ifeq ($(PLATFORM),rocm)
  SUBDIRS := $(foreach b,$(BENCHMARKS),$(b)/hip) store_ack_latency/hip instruction_fetch_layout/hip
else
  SUBDIRS := $(foreach b,$(BENCHMARKS),$(if $(wildcard $(b)/cuda/Makefile),$(b)/cuda,$(b)/hip))
  SUBDIRS += $(foreach b,$(CUDA_BENCHMARKS),$(b)/cuda)
endif

.PHONY: all clean $(SUBDIRS)

all: $(SUBDIRS)

$(SUBDIRS):
	$(MAKE) -C $@ PLATFORM=$(PLATFORM)

clean:
	for b in $(SUBDIRS); do \
		$(MAKE) -C $$b clean PLATFORM=$(PLATFORM); \
	done
