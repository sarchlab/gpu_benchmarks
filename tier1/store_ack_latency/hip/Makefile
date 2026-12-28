GPUBENCH_ARCH ?= gfx942
PLATFORM ?= auto
ifeq ($(PLATFORM),auto)
  override PLATFORM := $(if $(wildcard /opt/rocm),rocm,cuda)
endif

TARGET := store_ack_latency
COMMON := ../../../common_hip
SOURCE := ../../memory_level_bandwidth/hip/memory_level_bandwidth.S
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_LLVM ?= $(ROCM_PATH)/lib/llvm/bin
KERNELS := $(addprefix $(TARGET)_k,1 2 4 8 16 32 64)
HSACOS := $(KERNELS:=.hsaco)
BLOBS := $(KERNELS:=_blob.o)

.PHONY: all clean check-isa
ifeq ($(PLATFORM)-$(GPUBENCH_ARCH),rocm-gfx942)
all: $(TARGET)

$(HSACOS): $(TARGET)_k%.hsaco: $(SOURCE)
	$(ROCM_LLVM)/clang -x assembler-with-cpp -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx942 \
	  -DKERNEL=$(@:.hsaco=) -DBURST=$* -DLOG2_BURST=$(shell python3 -c 'print(($*).bit_length()-1)') \
	  -DVGPRS=8 -DSTORE -DMAX_GROUP_THREADS=448 -c $< -o $(@:.hsaco=.o)
	$(ROCM_LLVM)/ld.lld -shared $(@:.hsaco=.o) -o $@

%_blob.o: %.hsaco
	ld -r -b binary -z noexecstack $< -o $@

$(TARGET): $(TARGET).hip $(BLOBS) $(wildcard $(COMMON)/*.h)
	$(HIPCC) -O3 -std=c++17 --offload-arch=gfx942 $< $(BLOBS:%=-Wl,%) -o $@

check-isa: $(HSACOS)
	python3 ../../../tests/memory_level_bandwidth_isa.py $(ROCM_LLVM)/llvm-objdump $(ROCM_LLVM)/llvm-readobj gfx942 $(HSACOS)
else
all $(TARGET) check-isa:
	@echo "$(TARGET) requires ROCm and gfx942"
endif

clean:
	$(RM) $(TARGET) $(HSACOS) $(HSACOS:.hsaco=.o) $(BLOBS)
