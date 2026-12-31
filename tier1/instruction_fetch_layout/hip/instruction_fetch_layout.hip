#include "../../../common_hip/bench_timing.h"
#include "../../../common_hip/cdna_arch.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <algorithm>

extern "C" const unsigned char _binary_instruction_fetch_layout_hsaco_start[];

namespace {
[[noreturn]] void fail(const char *why) {
    std::fprintf(stderr, "instruction_fetch_layout: %s\n", why);
    std::exit(EXIT_FAILURE);
}

unsigned choice(const char *key, std::initializer_list<unsigned> allowed) {
    const char *value = std::getenv(key);
    if (!value) return *allowed.begin();
    for (unsigned n : allowed)
        if (value == std::to_string(n)) return n;
    fail(key);
}
}  // namespace

int main() {
    const unsigned shift = choice("BENCH_PARAM_shift_bytes", {0, 64, 128, 256, 508, 512, 516, 768});
    const unsigned groups = choice("BENCH_PARAM_workgroups", {1, 16});
    const unsigned waves = choice("BENCH_PARAM_waves_per_group", {4});
    const unsigned launches = choice("BENCH_PARAM_launch_count", {2});
    const char *warm = std::getenv("BENCH_PARAM_vector_add_warmup");
    if (warm && std::strcmp(warm, "true") && std::strcmp(warm, "false"))
        fail("BENCH_PARAM_vector_add_warmup");

    int device;
    hipDeviceProp_t props;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&props, device));
    if (!bench_cdna_arch(props.gcnArchName) || std::strncmp(props.gcnArchName, "gfx942", 6))
        fail("requires gfx942");

    const auto symbol = "instruction_fetch_layout_" + std::to_string(shift);
    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_instruction_fetch_layout_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, symbol.c_str()));

    // FP32 NN 64x64x64 with alpha 1, beta 0. The setup only does address
    // arithmetic on the four matrix pointers. Supply nulls in both replays.
    uint32_t setup[26] = {
        1, 0x20104001, 0x4c080006, 16, 64, 64, 1, 64,
        0, 0, 0, 0, 64, 0, 64, 0, 0x3f800000, 0, 0, 0, 0, 0, 64, 0, 64, 0,
    };
    constexpr uint32_t untouched = 0xfeedc0de;
    const unsigned slots = groups * waves;
    // A separate error word per launch and wave. The normal path never
    // accesses these words. Mapped memory avoids even a setup copy kernel
    // before the first launch. Clock logs stay in the collector's GPU buffer.
    uint32_t *flags;
    BENCH_TIMING_CHECK(hipHostMalloc(&flags, launches * slots * sizeof(*flags), hipHostMallocMapped));
    std::fill_n(flags, launches * slots, untouched);
    void *mapped;
    BENCH_TIMING_CHECK(hipHostGetDevicePointer(&mapped, flags, 0));
    auto *device_flags = static_cast<uint32_t *>(mapped);

    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_lap_t total{};
    bench_pass_warm();
    for (unsigned i = 0; i < launches; ++i) {
        auto *errors = device_flags + i * slots;
        void *args[] = {setup, &errors};
        const auto lap = bench_time_op(&timer, [&] {
            BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, groups, 1, 1, 64 * waves, 1, 1,
                                                    0, nullptr, args, nullptr));
        });
        bench_lap_add(&total, lap);
    }
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        BENCH_TIMING_CHECK(hipDeviceSynchronize());
        for (unsigned i = 0; i < launches * slots; ++i)
            if (flags[i] != untouched) fail("GEMM setup register mismatch");
    }
    BENCH_TIMING_CHECK(hipHostFree(flags));
    BENCH_TIMING_CHECK(hipModuleUnload(module));

    char fields[320];
    std::snprintf(fields, sizeof(fields),
                  "\"shift_bytes\":%u,\"workgroups\":%u,\"waves_per_group\":%u,\"launch_count\":%u,"
                  "\"vector_add_warmup\":%s,\"verification\":\"%s\"",
                  shift, groups, waves, launches, bench_vector_add_warmup() ? "true" : "false",
                  bench_verification_label("setup_flags_v1"));
    bench_emit_iter(symbol.c_str(), 0, &total, fields);
    bench_emit_summary(total.gpu_ms);
}
