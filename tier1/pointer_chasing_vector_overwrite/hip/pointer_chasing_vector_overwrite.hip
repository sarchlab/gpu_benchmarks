#include "../../../common_hip/bench_timing.h"
#include "../../pointer_chasing_vector/hip/chase_kernel.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

extern "C" const unsigned char _binary_pointer_chase_prepare_hsaco_start[];

namespace {
constexpr uint32_t spacing = 128;
constexpr uint32_t bytes = 80u << 20;
constexpr uint32_t scratch_bytes = 768u << 20;
constexpr uint32_t nodes = bytes / spacing;
constexpr uint32_t threads = 256;

[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "pointer_chasing_vector_overwrite: %s\n", reason);
    std::printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", reason);
    std::exit(EXIT_FAILURE);
}
std::string setting(const char *name, const char *fallback) {
    const char *value = std::getenv(name);
    return value ? value : fallback;
}
bool option(const char *name, const char *first, const char *second) {
    auto value = setting(name, first);
    if (value == first) return false;
    if (value == second) return true;
    fail("unknown cache preparation or copy target");
}
uint32_t count() {
    const auto value = setting("BENCH_PARAM_num_accesses", "65536");
    for (uint32_t n : {65536u, 163840u, 327680u, nodes}) {
        if (value == std::to_string(n)) return n;
    }
    fail("unsupported num_accesses");
}
void prepare(hipFunction_t kernel, uint32_t *dst, uint32_t *table, uint32_t size) {
    void *args[] = {&dst, &table};
    BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, size / spacing / threads, 1, 1,
                                            threads, 1, 1, 0, nullptr, args, nullptr));
}
}
int main() {
    const uint32_t accesses = count();
    const bool swept = option("BENCH_PARAM_initial_state", "gpu_written", "swept");
    const bool other = option("BENCH_PARAM_copy_target", "same", "other");
    int dev;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&dev));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, dev));
    if (std::string(prop.gcnArchName).substr(0, std::strcspn(prop.gcnArchName, ":")) != "gfx942")
        fail("requires gfx942");

    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_pointer_chase_prepare_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, "pointer_chase_prepare"));

    uint32_t *a, *b, *table, *scratch = nullptr, *result, *host;
    BENCH_TIMING_CHECK(hipMalloc(&a, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&b, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&table, nodes * sizeof(uint32_t)));
    if (swept) BENCH_TIMING_CHECK(hipMalloc(&scratch, scratch_bytes));
    BENCH_TIMING_CHECK(hipMalloc(&result, 2 * sizeof(uint32_t)));
    BENCH_TIMING_CHECK(hipHostMalloc(&host, bytes, hipHostMallocDefault));
    std::vector<uint32_t> order(nodes), packed(nodes);
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937 rng(42);
    std::shuffle(order.begin(), order.end(), rng);
    std::fill_n(host, bytes / sizeof(uint32_t), 0u);
    for (uint32_t i = 0; i < nodes; ++i) {
        const uint32_t next = order[(i + 1) % nodes] * spacing;
        packed[order[i]] = next;
        host[order[i] * (spacing / sizeof(uint32_t))] = next;
    }
    uint32_t ends[2] = {UINT32_MAX, UINT32_MAX};
    BENCH_TIMING_CHECK(hipMemcpy(table, packed.data(), nodes * sizeof(uint32_t), hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemcpy(result, ends, sizeof(ends), hipMemcpyHostToDevice));
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    prepare(kernel, a, table, bytes);
    if (swept) prepare(kernel, scratch, nullptr, scratch_bytes);
    BENCH_TIMING_CHECK(hipDeviceSynchronize());
    BENCH_TIMING_CHECK(hipMemcpy(other ? b : a, host, bytes, hipMemcpyHostToDevice));

    const uint32_t start = order.front() * spacing;
    bench_lap_t lap = bench_time_op(&timer, [&] {
        vector_pointer_chase_kernel<<<1, 1>>>(a, start, accesses, result);
        vector_pointer_chase_kernel<<<1, 1>>>(a, start, accesses, result + 1);
    });
    bench_timer_destroy(&timer);
    if (bench_cpu_verify()) {
        BENCH_TIMING_CHECK(hipMemcpy(ends, result, sizeof(ends), hipMemcpyDeviceToHost));
        const uint32_t expected = order[accesses % nodes] * spacing;
        if (ends[0] != expected || ends[1] != expected) fail("incorrect terminal offset");
    }
    char params[384];
    std::snprintf(params, sizeof(params), "\"num_accesses\":%u,\"initial_state\":\"%s\","
                  "\"copy_target\":\"%s\",\"active_lanes\":1,\"array_bytes\":%u,\"start_offset\":%u,"
                  "\"vector_add_warmup\":%s,\"verification\":\"%s\"", accesses,
                  swept ? "swept" : "gpu_written", other ? "other" : "same", bytes, start,
                  bench_vector_add_warmup() ? "true" : "false", bench_verification_label("terminal_offsets_v1"));
    bench_emit_iter("vector_pointer_chase_kernel", 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
    BENCH_TIMING_CHECK(hipHostFree(host));
    BENCH_TIMING_CHECK(hipFree(result));
    if (swept) BENCH_TIMING_CHECK(hipFree(scratch));
    BENCH_TIMING_CHECK(hipFree(table));
    BENCH_TIMING_CHECK(hipFree(b));
    BENCH_TIMING_CHECK(hipFree(a));
    BENCH_TIMING_CHECK(hipModuleUnload(module));
}
