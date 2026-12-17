/**
 * micro.h — parameter and checking helpers of the tier1 memory, loop and
 * instruction microbenchmarks (strided_read, cu_vmem, instruction_cost, ...).
 *
 * Reads that must happen one group after another use a runtime zero: the next
 * address adds (loaded value & zero), where `zero` is a kernel argument that
 * is always 0. The compiler cannot know that, so it can neither merge the
 * repeated loads nor issue the next group before the previous one returned.
 * Volatile accesses are not used for this: PTX gives them the semantics of
 * system-scope loads, which may not be served by the L1 cache.
 */

#ifndef MICRO_H
#define MICRO_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "bench_timing.h"

#define CUDA_CHECK(call) BENCH_TIMING_CHECK(call)

/* Threads of a warp. The HIP versions call it a wave (64 threads). */
#define WARP 32u

[[noreturn]] static inline void micro_fail(const std::string &message)
{
    fprintf(stderr, "%s\n", message.c_str());
    exit(EXIT_FAILURE);
}

/* BENCH_PARAM_<name> as an unsigned integer in [lo, hi]. */
static inline uint32_t micro_uint(const char *name, uint32_t fallback, uint32_t lo, uint32_t hi)
{
    const std::string key = std::string("BENCH_PARAM_") + name;
    const char *text = getenv(key.c_str());
    if (!text) return fallback;
    const unsigned long long value = strtoull(text, NULL, 10);
    if (!*text || strspn(text, "0123456789") != strlen(text) || value < lo || value > hi)
        micro_fail("Invalid " + key + ": " + text);
    return (uint32_t)value;
}

/* BENCH_PARAM_<name> as one of the given words. */
static inline std::string micro_choice(const char *name, const char *fallback,
                                       std::initializer_list<const char *> allowed)
{
    const std::string key = std::string("BENCH_PARAM_") + name;
    const char *text = getenv(key.c_str());
    if (!text) return fallback;
    for (const char *choice : allowed)
        if (strcmp(choice, text) == 0) return choice;
    micro_fail("Invalid " + key + ": " + text);
}

/* Device copy of a host vector. cudaMalloc aligns to 256 bytes. */
template <typename T>
static inline T *micro_upload(const std::vector<T> &host)
{
    T *device = NULL;
    CUDA_CHECK(cudaMalloc(&device, host.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

/* Host copy of device memory, which is freed. */
template <typename T>
static inline std::vector<T> micro_download(T *device, size_t count)
{
    std::vector<T> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device));
    return host;
}

/* Compares device memory with the expected contents and frees it. */
static inline void micro_expect(const char *what, uint32_t *device,
                                const std::vector<uint32_t> &expected)
{
    const std::vector<uint32_t> actual = micro_download(device, expected.size());
    for (size_t i = 0; i < actual.size(); ++i)
        if (actual[i] != expected[i])
            micro_fail(std::string("verification MISMATCH: ") + what + " word " +
                       std::to_string(i) + " is " + std::to_string(actual[i]) + ", expected " +
                       std::to_string(expected[i]));
}

/* Test pattern of input buffers. */
static inline uint32_t micro_word(size_t i) { return 0x9e3779b9u ^ (uint32_t)i; }

static inline std::vector<uint32_t> micro_pattern(size_t words)
{
    std::vector<uint32_t> data(words);
    for (size_t i = 0; i < words; ++i) data[i] = micro_word(i);
    return data;
}

/* Stores that the compiler neither removes nor moves out of a loop. The
 * pointers come from cudaMalloc, so generic and global addresses are equal. */
__device__ __forceinline__ void micro_store(uint32_t *p, uint32_t v)
{
    asm volatile("st.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void micro_store2(uint32_t *p, uint32_t a, uint32_t b)
{
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" : : "l"(p), "r"(a), "r"(b) : "memory");
}

__device__ __forceinline__ void micro_store4(uint32_t *p, uint32_t a, uint32_t b, uint32_t c,
                                             uint32_t d)
{
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 : : "l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

__device__ __forceinline__ uint32_t micro_sum(uint4 v) { return v.x + v.y + v.z + v.w; }

#endif /* MICRO_H */
