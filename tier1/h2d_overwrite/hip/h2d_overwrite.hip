#include "../../../common_hip/bench_timing.h"
#include "../../global_memory_concurrency/hip/layout.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
extern const unsigned char _binary_global_memory_read_hsaco_start[];
extern const unsigned char _binary_h2d_prepare_hsaco_start[];
}

namespace {
constexpr uint32_t mib = 1u << 20;
constexpr uint32_t sweep_bytes = 768 * mib;

[[noreturn]] void fail(const std::string &why) {
    std::fprintf(stderr, "h2d_overwrite: %s\n", why.c_str());
    std::printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", why.c_str());
    std::exit(EXIT_FAILURE);
}

std::string setting(const char *name, const char *fallback) {
    const char *value = std::getenv(name);
    return value ? value : fallback;
}

uint32_t payload_mib() {
    const auto value = setting("BENCH_PARAM_payload_mib", "48");
    for (uint32_t size = 48; size <= 112; size += 8) {
        if (std::to_string(size) == value) return size;
    }
    fail("payload_mib must be 48 to 112 in steps of 8");
}

bool option(const char *name, const char *first, const char *second) {
    const auto value = setting(name, first);
    if (value == first) return false;
    if (value == second) return true;
    fail(std::string("Unsupported ") + name);
}

void launch(hipFunction_t kernel, uint32_t *data, uint32_t *status, Geometry g, uint32_t seed) {
    void *args[] = {&data, &status, &g.words, &g.first_limit, &g.step_words, &seed};
    BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, g.groups, 1, 1, threads_per_group, 1, 1,
                                            0, nullptr, args, nullptr));
}

uint32_t status_words(Geometry geometry) {
    return geometry.groups * words_per_status_line;
}

void check_status(const uint32_t *status, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        if (status[i] != (i % words_per_status_line < waves_per_group ? 0u : untouched)) {
            fail("incorrect read result, missing completion, or damaged status padding");
        }
    }
}
} // namespace

int main() {
    const uint32_t size = payload_mib(), bytes = size * mib;
    const bool swept = option("BENCH_PARAM_initial_state", "gpu_written", "swept");
    const bool other = option("BENCH_PARAM_copy_target", "same", "other");
    const bool fixed = option("BENCH_PARAM_grid", "cfd5", "fixed8");
    const auto fill = geometry(bytes, 0);
    const auto sweep = geometry(sweep_bytes, 0);
    const auto read = geometry(bytes, fixed ? 8 : 0);

    int dev;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&dev));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, dev));
    if (std::strncmp(prop.gcnArchName, "gfx942", 6) != 0 ||
        (prop.gcnArchName[6] != ':' && prop.gcnArchName[6] != '\0')) fail("requires gfx942");

    hipModule_t fill_module, read_module;
    hipFunction_t fill_kernel, read_kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&fill_module, _binary_h2d_prepare_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleLoadData(&read_module, _binary_global_memory_read_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&fill_kernel, fill_module, "h2d_prepare"));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&read_kernel, read_module, "global_memory_read"));

    uint32_t *a, *b, *scratch, *flags, *pinned;
    BENCH_TIMING_CHECK(hipMalloc(&a, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&b, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&scratch, sweep_bytes));
    const uint32_t fill_n = status_words(fill), sweep_n = status_words(sweep), read_n = status_words(read);
    std::vector<uint32_t> checks(fill_n + sweep_n + 2 * read_n, untouched);
    const size_t checks_bytes = checks.size() * sizeof(uint32_t);
    BENCH_TIMING_CHECK(hipMalloc(&flags, checks_bytes));
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
         reinterpret_cast<uintptr_t>(scratch) | reinterpret_cast<uintptr_t>(flags)) % 128 != 0)
        fail("Device allocations must be 128-byte aligned");
    BENCH_TIMING_CHECK(hipHostMalloc(&pinned, bytes, hipHostMallocDefault));
    for (uint32_t i = 0; i < fill.words; ++i) pinned[i] = pattern(i);
    BENCH_TIMING_CHECK(hipMemcpy(flags, checks.data(), checks_bytes, hipMemcpyHostToDevice));

    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    // A stale line must fail the read check in the same-target arm.
    launch(fill_kernel, a, flags, fill, other ? 0u : 1u);
    if (swept) launch(fill_kernel, scratch, flags + fill_n, sweep, 0);
    BENCH_TIMING_CHECK(hipDeviceSynchronize());
    BENCH_TIMING_CHECK(hipMemcpy(other ? b : a, pinned, bytes, hipMemcpyHostToDevice));

    bench_lap_t laps[2];
    for (unsigned r = 0; r < 2; ++r) {
        laps[r] = bench_time_op(&timer, [&] {
            launch(read_kernel, a, flags + fill_n + sweep_n + r * read_n, read, 0);
        });
    }
    bench_timer_destroy(&timer);

    // Check both launches after the second read. No D2H copy changes residency between them.
    if (bench_cpu_verify()) {
        BENCH_TIMING_CHECK(hipMemcpy(checks.data(), flags, checks_bytes, hipMemcpyDeviceToHost));
        check_status(checks.data(), fill_n);
        if (swept) check_status(checks.data() + fill_n, sweep_n);
        for (unsigned r = 0; r < 2; ++r)
            check_status(checks.data() + fill_n + sweep_n + r * read_n, read_n);
    }
    // The suite's stdout format aggregates repeated launches by symbol. Kernel
    // trace retains the two separate dispatches used for calibration.
    bench_lap_t total = laps[0];
    bench_lap_add(&total, laps[1]);
    char params[320];
    std::snprintf(params, sizeof(params), "\"payload_mib\":%u,\"initial_state\":\"%s\","
                  "\"copy_target\":\"%s\",\"grid\":\"%s\",\"reads\":2,"
                  "\"verification\":\"%s\"", size, swept ? "swept" : "gpu_written",
                  other ? "other" : "same", fixed ? "fixed8" : "cfd5",
                  bench_verification_label("wave_status"));
    bench_emit_iter("global_memory_read", 0, &total, params);
    bench_emit_summary(total.gpu_ms);
    BENCH_TIMING_CHECK(hipHostFree(pinned));
    BENCH_TIMING_CHECK(hipFree(flags));
    BENCH_TIMING_CHECK(hipFree(scratch));
    BENCH_TIMING_CHECK(hipFree(b));
    BENCH_TIMING_CHECK(hipFree(a));
    BENCH_TIMING_CHECK(hipModuleUnload(read_module));
    BENCH_TIMING_CHECK(hipModuleUnload(fill_module));
}
