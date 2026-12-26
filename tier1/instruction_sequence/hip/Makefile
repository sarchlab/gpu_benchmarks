GPUBENCH_ARCH ?= gfx942
TARGET := instruction_sequence
PLATFORM ?= $(if $(wildcard /opt/rocm),rocm,cuda)
COMMON := ../../../common_hip
LW := ../../loop_wait/hip
ROCM_PATH ?= /opt/rocm
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
CFLAGS := -O3 -std=c++14 --offload-arch=$(GPUBENCH_ARCH)
HSACOS := sequence.hsaco loop_wait_kernels.hsaco
BLOBS := $(HSACOS:.hsaco=_blob.o)

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)
$(TARGET): $(TARGET).hip sequence.h $(LW)/loop_wait_host.h $(LW)/loop_wait_kernels.h \
           $(COMMON)/gfx942_loop_host.h $(COMMON)/gfx942_loop_kernels.h $(COMMON)/bench_timing.h \
           $(COMMON)/bench_warmup.h $(COMMON)/hip_cuda_compat.h $(BLOBS)
	hipcc $(CFLAGS) $< $(addprefix -Wl$(comma),$(BLOBS)) -o $@
comma := ,

# Build both objects locally so concurrent loop_wait builds never share outputs.
sequence.hsaco: sequence.S sequence.h
loop_wait_kernels.hsaco: $(LW)/loop_wait_kernels.S $(LW)/loop_wait_kernels.h
$(HSACOS): $(COMMON)/gfx942_loop_kernels.h
	$(ROCM_LLVM)/clang -x assembler-with-cpp --target=amdgcn-amd-amdhsa -mcpu=$(GPUBENCH_ARCH) -c $(filter %.S,$^) -o $(basename $@).o
	$(ROCM_LLVM)/ld.lld -shared $(basename $@).o -o $@
%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@
check-isa: all
	python3 ../../../tests/instruction_sequence_isa.py $(ROCM_LLVM)/llvm-objdump sequence.hsaco
else
all $(TARGET):
	@echo "instruction_sequence: gfx942 assembly, ROCm only"
endif
clean:
	$(RM) $(TARGET) $(HSACOS) $(BLOBS) $(HSACOS:.hsaco=.o)
