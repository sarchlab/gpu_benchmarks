GPUBENCH_ARCH ?= gfx942
PLATFORM ?= rocm
HIPCC ?= hipcc
HIPFLAGS ?= -O3 --offload-arch=$(GPUBENCH_ARCH)
ifeq ($(GPUBENCH_ARCH),gfx950)
  override HIPFLAGS += -DGPUBENCH_GFX950
endif
COMMON := ../aiter_common
.PHONY: all clean object
ifeq ($(PLATFORM),cuda)
all:
	@echo "Skipping ROCm-only $(TARGET)"
else
all: $(TARGET)
endif

object:
	python3 $(COMMON)/attention_object.py $(TARGET) > object.inc.tmp && mv object.inc.tmp object.inc

cases.inc: params.json $(COMMON)/cases.py
	python3 $(COMMON)/cases.py --header > $@.tmp && mv $@.tmp $@

$(TARGET): $(TARGET).hip cases.inc object $(COMMON)/attention.h $(COMMON)/attention_ref.h ../../common_hip/bench_timing.h ../../common_hip/bench_warmup.h ../../common_hip/hip_cuda_compat.h
	$(HIPCC) $(HIPFLAGS) -std=c++17 -I. $< -o $@

clean:
	rm -f $(TARGET) object.inc object.inc.tmp cases.inc cases.inc.tmp
