#pragma once

#include <hip/hip_runtime.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "bench_timing.h"

// Each active lane carries the same byte offset from one load to the next.
extern "C" __global__ void vector_pointer_chase_kernel(
    const uint32_t *chain, uint32_t offset, uint32_t accesses, uint32_t *result)
{
#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__gfx942__)
#error "vector_pointer_chase_kernel requires gfx942"
#endif
    asm volatile(
        "1:\n\t"
        "global_load_dword %0, %0, %2\n\t"
        "s_waitcnt vmcnt(0)\n\t"
        "s_sub_u32 %1, %1, 1\n\t"
        "s_cmp_lg_u32 %1, 0\n\t"
        "s_cbranch_scc1 1b"
        : "+&v"(offset), "+&s"(accesses) : "s"(chain) : "scc", "memory");
    result[threadIdx.x] = offset;
#endif
}

static uint64_t parameter(const char *name, const char *fallback, uint64_t max)
{
    const char *str = getenv(name);
    if (!str) str = fallback;
    char *end;
    errno = 0;
    unsigned long long value = strtoull(str, &end, 10);
    if (!*str || strspn(str, "0123456789") != strlen(str) || *end ||
        errno || value > max) {
        fprintf(stderr, "Invalid %s: %s\n", name, str);
        exit(EXIT_FAILURE);
    }
    return value;
}

static void require_gfx942(const char *name)
{
    int device;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, device));
    if (strcspn(prop.gcnArchName, ":") != strlen("gfx942") ||
        strncmp(prop.gcnArchName, "gfx942", strlen("gfx942"))) {
        fprintf(stderr, "%s requires gfx942, found %s\n", name, prop.gcnArchName);
        exit(EXIT_FAILURE);
    }
}
