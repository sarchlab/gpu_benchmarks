// Instantiate the same vectorized OPUS plain RMSNorm as tier3/aiter_rmsnorm.
// Emit one ELF per storage type so the loader can bind the exact kernel name.
#include <hip/hip_runtime.h>
#include "rmsnorm.h"

namespace aiter {
#ifdef BF16
using Type = bf16_t;
#else
using Type = fp16_t;
#endif
template __global__ void rmsnorm_opus_kernel<rmsnorm_opus_traits<Type, 8>, false>(
    void*, const void*, const void*, void*, void*, float, int, int, int, int);
} // namespace aiter
