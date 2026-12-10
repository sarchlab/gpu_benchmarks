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
HSACOS := pointer_chase_prepare.hsaco
BLOBS := $(HSACOS:.hsaco=_blob.o)

.PHONY: all clean check-isa
ifeq ($(PLATFORM),rocm)
all: $(TARGET)

$(HSACOS): %.hsaco: %.S
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx942 -c $< -o $*.o
	$(ROCM_LLVM)/ld.lld -shared $*.o -o $@

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(CHASE) $(BLOBS) $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++14 --offload-arch=gfx942 $< $(BLOBS:%=-Wl,%) -o $@

check-isa: $(TARGET)
	python3 ../../../tests/pointer_chasing_vector_isa.py $(ROCM_LLVM) $(TARGET)
else
all:
	@echo "$(TARGET) requires ROCm and gfx942"
endif

clean:
	$(RM) $(TARGET) $(HSACOS:.hsaco=.o) $(HSACOS) $(BLOBS)
