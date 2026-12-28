// One workgroup, K stores per vmcnt(0), one measured dispatch.
#include "../../../common_hip/bench_timing.h"
#include "../../../common_hip/cdna_arch.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr size_t alignment = 2 * 1024 * 1024;
constexpr size_t slab_words = 1024 / sizeof(uint32_t);
constexpr uint32_t untouched = 0xa5a5a5a5;
constexpr uint32_t guard = 0xdefaced;

#define BURSTS(X) X(1) X(2) X(4) X(8) X(16) X(32) X(64)
#define DECLARE(k) extern const unsigned char _binary_store_ack_latency_k##k##_hsaco_start[];
extern "C" {
BURSTS(DECLARE)
}

[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "store_ack_latency: %s\n", reason);
    std::exit(EXIT_FAILURE);
}

uint32_t parameter(const char *key, uint32_t fallback, uint32_t minimum, uint32_t maximum) {
    const char *text = std::getenv(key);
    if (!text) return fallback;
    uint32_t value;
    const char *end = text + std::strlen(text);
    auto result = std::from_chars(text, end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < minimum || value > maximum)
        fail(key);
    return value;
}

const unsigned char *image(uint32_t burst) {
#define ENTRY(k) case k: return _binary_store_ack_latency_k##k##_hsaco_start;
    switch (burst) {
        BURSTS(ENTRY)
        default: fail("BENCH_PARAM_burst");
    }
}

void check(uint32_t *device, const std::vector<uint32_t> &expected) {
    std::vector<uint32_t> actual(expected.size());
    BENCH_TIMING_CHECK(hipMemcpy(actual.data(), device, actual.size() * sizeof(uint32_t),
                                hipMemcpyDeviceToHost));
    if (actual != expected) fail("payload, padding or guard mismatch");
}
}  // namespace

int main() {
    const auto burst = parameter("BENCH_PARAM_burst", 8, 1, 64);
    const auto code = image(burst);
    const auto waves = parameter("BENCH_PARAM_waves", 1, 1, 7);
    const auto offset = parameter("BENCH_PARAM_offset_bytes", 0, 0, 2048);
    if (offset != 0 && offset != 2048) fail("BENCH_PARAM_offset_bytes");
    // Keep both the per-wave instruction count and the byte offsets in 32 bits.
    uint32_t slabs = parameter("BENCH_PARAM_kib_per_wave", 512, 1, 16384);
    uint32_t sweeps = parameter("BENCH_PARAM_sweeps", 64, 1, 65535);
    const auto groups = parameter("BENCH_PARAM_workgroups", 1, 1, 1);
    const char *warm = std::getenv("BENCH_PARAM_vector_add_warmup");
    if (warm && std::strcmp(warm, "true") && std::strcmp(warm, "false"))
        fail("BENCH_PARAM_vector_add_warmup");

    int device;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, device));
    if (!bench_cdna_arch(prop.gcnArchName) || std::strncmp(prop.gcnArchName, "gfx942", 6))
        fail("requires gfx942");

    const auto symbol = "store_ack_latency_k" + std::to_string(burst);
    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, code));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, symbol.c_str()));

    // Use the same allocation and copy sizes for both offsets. One guard slab
    // precedes the aligned base. Two slabs of padding accommodate either shift.
    const size_t words = waves * slabs * slab_words;
    const size_t first = slab_words + offset / sizeof(uint32_t);
    std::vector<uint32_t> data(words + 4 * slab_words, untouched);
    std::vector<uint32_t> sums(waves * 64 + slab_words, untouched);
    std::fill_n(data.begin(), slab_words, guard);
    std::fill_n(data.end() - slab_words, slab_words, guard);
    std::fill_n(sums.end() - slab_words, slab_words, guard);
    uint32_t *allocation, *gpu_sums;
    BENCH_TIMING_CHECK(hipMalloc(&allocation, data.size() * sizeof(uint32_t) + alignment));
    BENCH_TIMING_CHECK(hipMalloc(&gpu_sums, sums.size() * sizeof(uint32_t)));
    const uintptr_t start = reinterpret_cast<uintptr_t>(allocation + slab_words);
    auto *base = reinterpret_cast<uint32_t *>((start + alignment - 1) & ~(alignment - 1));
    auto *gpu_data = base - slab_words;
    auto *payload = gpu_data + first;
    BENCH_TIMING_CHECK(hipMemcpy(gpu_data, data.data(), data.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemcpy(gpu_sums, sums.data(), sums.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

    uint32_t remainder = 0, unused = 0;
    void *args[] = {&payload, &gpu_sums, &slabs, &remainder, &sweeps, &unused};
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    const auto lap = bench_time_op(&timer, [&]() {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, groups, 1, 1, waves * 64, 1, 1,
                                                0, 0, args, nullptr));
    });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        for (size_t i = 0; i < words; ++i)
            data[first + i] = 0x5a5a0000u ^ (i % slab_words);
        check(gpu_data, data);
        check(gpu_sums, sums);  // Only the load variant of the shared assembly writes here.
    }
    BENCH_TIMING_CHECK(hipFree(gpu_sums));
    BENCH_TIMING_CHECK(hipFree(allocation));
    BENCH_TIMING_CHECK(hipModuleUnload(module));

    char params[512];
    std::snprintf(params, sizeof(params),
                  "\"burst\":%u,\"waves\":%u,\"offset_bytes\":%u,\"kib_per_wave\":%u,"
                  "\"sweeps\":%u,\"workgroups\":%u,\"threads_per_block\":%u,"
                  "\"payload_bytes_moved\":%llu,\"verification\":\"%s\"",
                  burst, waves, offset, slabs, sweeps, groups, waves * 64,
                  static_cast<unsigned long long>(words) * sizeof(uint32_t) * sweeps,
                  bench_verification_label("full_cpu_v1"));
    bench_emit_iter(symbol.c_str(), 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
