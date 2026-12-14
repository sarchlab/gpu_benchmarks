TARGET := aiter_per_token_quant
include ../aiter_common/build.mk

# Upstream gemm_dispatch_utils.h gates the device query helpers on USE_ROCM.
HIPFLAGS += -DUSE_ROCM
