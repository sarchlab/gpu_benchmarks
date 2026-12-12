#include "../../../common_hip/bench_timing.h"
#include "ring.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" const unsigned char _binary_l2_index_probe_hsaco_start[];

namespace {
[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "l2_index_probe: %s\n", reason);
    std::printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", reason);
    std::exit(EXIT_FAILURE);
}

uint32_t count() {
    const char *arg = std::getenv("BENCH_PARAM_base_count");
    if (!arg) return 1;
    for (uint32_t i = 1; i <= 24; ++i)
        if (arg == std::to_string(i)) return i;
    fail("unsupported base_count");
}
}

int main() {
    const auto bases = count();
    const char *p = std::getenv("BENCH_PARAM_pattern");
    const char *l = std::getenv("BENCH_PARAM_layout");
    const std::string pattern = p ? p : "modulo";
    const std::string layout = l ? l : "single";
    if (pattern != "modulo" && pattern != "xor" && pattern != "spread")
        fail("unsupported pattern");
    if (layout != "single" && layout != "tile" && layout != "tile_shifted")
        fail("unsupported layout");

    int dev;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&dev));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, dev));
    if (std::strncmp(prop.gcnArchName, "gfx942", 6) ||
        (prop.gcnArchName[6] && prop.gcnArchName[6] != ':')) fail("requires gfx942");

    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_l2_index_probe_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, "l2_index_probe"));
    uint32_t *allocation, *result, *host;
    uint32_t checks[2] = {UINT32_MAX, UINT32_MAX};
    BENCH_TIMING_CHECK(hipMalloc(&allocation, 2 * probe::bytes));
    const uintptr_t mask = probe::bytes - 1;
    auto data = reinterpret_cast<uint32_t *>((reinterpret_cast<uintptr_t>(allocation) + mask) & ~mask);
    BENCH_TIMING_CHECK(hipMalloc(&result, sizeof(checks)));
    BENCH_TIMING_CHECK(hipHostMalloc(&host, probe::bytes, hipHostMallocDefault));
    std::fill_n(host, probe::bytes / sizeof(uint32_t), 0u);
    const auto nodes = probe::offsets(bases, pattern, layout);
    for (size_t i = 0; i < nodes.size(); ++i)
        host[nodes[i] / sizeof(uint32_t)] = nodes[(i + 1) % nodes.size()];
    uint32_t steps = layout == "single" ? 2049 : 8193;
    uint32_t start = nodes.front();
    void *args[] = {&data, &result, &steps, &start};
    BENCH_TIMING_CHECK(hipMemcpy(result, checks, sizeof(checks), hipMemcpyHostToDevice));

    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    BENCH_TIMING_CHECK(hipMemcpy(data, host, probe::bytes, hipMemcpyHostToDevice));
    bench_lap_t lap = bench_time_op(&timer, [&] {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr));
    });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        BENCH_TIMING_CHECK(hipMemcpy(checks, result, sizeof(checks), hipMemcpyDeviceToHost));
        uint32_t sum = 0;
        for (uint32_t i = 1; i <= steps; ++i) sum += nodes[i % nodes.size()];
        if (checks[0] != nodes[steps % nodes.size()] || checks[1] != sum)
            fail("incorrect final offset or checksum");
    }
    char params[384];
    std::snprintf(params, sizeof(params), "\"base_count\":%u,\"pattern\":\"%s\",\"layout\":\"%s\","
                  "\"steps\":%u,\"vector_add_warmup\":%s,\"verification\":\"%s\"",
                  bases, pattern.c_str(), layout.c_str(), steps, bench_vector_add_warmup() ? "true" : "false",
                  bench_verification_label("offset_and_sum_v1"));
    bench_emit_iter("l2_index_probe", 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
    BENCH_TIMING_CHECK(hipHostFree(host));
    BENCH_TIMING_CHECK(hipFree(result));
    BENCH_TIMING_CHECK(hipFree(allocation));
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    return 0;
}
