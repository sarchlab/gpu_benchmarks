PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm/bin/hipcc),rocm,cuda)
endif
TARGET := pointer_chasing_vector_overwrite
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
CHASE := ../../pointer_chasing_vector/hip/chase_kernel.h
COMMON := ../../../common_hip

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

pointer_chase_prepare.o: pointer_chase_prepare.S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx942 -c $< -o $@

pointer_chase_prepare.hsaco: pointer_chase_prepare.o
	$(ROCM_LLVM)/ld.lld -shared $< -o $@

pointer_chase_prepare_blob.o: pointer_chase_prepare.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(CHASE) pointer_chase_prepare_blob.o $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=gfx942 $< -Wl,pointer_chase_prepare_blob.o -o $@

check-isa: $(TARGET)
	python3 ../../../tests/pointer_chasing_vector_isa.py $(ROCM_LLVM) $(TARGET)
else
all:
	@echo "$(TARGET) requires ROCm and gfx942"
endif

clean:
	$(RM) $(TARGET) pointer_chase_prepare.o pointer_chase_prepare.hsaco pointer_chase_prepare_blob.o
