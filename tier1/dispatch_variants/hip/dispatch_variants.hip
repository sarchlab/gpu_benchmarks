#include "../../../common_hip/cdna_arch.h"
#include "../../../common_hip/bench_timing.h"
#include "../../../tier2/shoc_stencil2d/hip/cpu_reference.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

extern "C" const unsigned char _binary_dispatch_variants_hsaco_start[];

namespace {
[[noreturn]] void fail(const std::string &reason) {
    std::fprintf(stderr, "dispatch_variants: %s\n", reason.c_str());
    std::exit(EXIT_FAILURE);
}

std::string choice(const char *key, std::initializer_list<const char *> values) {
    const char *value = std::getenv(key);
    if (!value) return *values.begin();
    for (auto candidate : values)
        if (!std::strcmp(value, candidate)) return candidate;
    fail(key);
}

// Permit geometry controls outside the published sweep for direct experiments.
int side(const char *key, int fallback, int maximum) {
    const char *value = std::getenv(key);
    if (!value) return fallback;
    for (int i = 1; i <= maximum; ++i)
        if (value == std::to_string(i)) return i;
    fail(key);
}

void check_buffer(float *device, const std::vector<float> &expected, int n, bool stencil) {
    std::vector<float> actual(expected.size());
    BENCH_TIMING_CHECK(hipMemcpy(actual.data(), device, actual.size() * sizeof(float),
                                hipMemcpyDeviceToHost));
    for (int i = 0; i < n*n; ++i) {
        const bool interior = i / n > 0 && i / n < n-1 && i % n > 0 && i % n < n-1;
        if (stencil && interior) {
            if (std::fabs(expected[i] - actual[i]) <= 1e-5f) continue;
        } else if (!std::memcmp(&actual[i], &expected[i], sizeof(float))) {
            continue;
        }
        fail("buffer mismatch at index " + std::to_string(i));
    }
}

void save_laps(const std::vector<bench_lap_t> &laps) {
    const char *path = std::getenv("GPUBENCH_DISPATCH_LAPS");
    if (!path) return;
    auto file = std::fopen(path, "wx");
    if (!file) fail("cannot create per-launch CSV");
    std::fprintf(file, "launch,event_ms,host_ms\n");
    for (size_t i = 0; i < laps.size(); ++i)
        std::fprintf(file, "%zu,%.9g,%.9g\n", i + 1, laps[i].gpu_ms, laps[i].host_ms);
    const bool error = std::ferror(file);
    if (std::fclose(file) || error) fail("cannot write per-launch CSV");
}
}  // namespace

int main() {
    const std::string variant = choice("BENCH_PARAM_variant",
        {"bare", "unused_args", "same_end", "cp_end", "one_read", "arg_only", "stencil2d_kernel"});
    const int count = std::stoi(choice("BENCH_PARAM_launch_count", {"1", "16", "256", "4096"}));
    const int grid = side("BENCH_PARAM_grid_side", 4, 16);
    const int block = side("BENCH_PARAM_block_side", 16, 32);
    int n = grid * block;
    if (n < 3) fail("input needs at least one interior cell");
    const auto warm = choice("BENCH_PARAM_vector_add_warmup", {"false", "true"});

    int device;
    hipDeviceProp_t properties;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&properties, device));
    const char *arch = properties.gcnArchName;
    if (!bench_cdna_arch(arch)) fail("requires gfx942 or gfx950");

    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_dispatch_variants_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, variant.c_str()));

    std::vector<float> x(n*n), y(n*n);
    for (int i = 0; i < n*n; ++i) x[i] = (i * 11 + 7) % 31 / 32.0f;
    const size_t bytes = x.size() * sizeof(float);
    float *src, *dst;
    BENCH_TIMING_CHECK(hipMalloc(&src, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&dst, bytes));
    BENCH_TIMING_CHECK(hipMemcpy(src, x.data(), bytes, hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemcpy(dst, y.data(), bytes, hipMemcpyHostToDevice));

    void *args[] = {&src, &dst, &n};
    void **params = variant == "bare" ? nullptr : args;
    bench_timer_t timer;
    bench_timer_create(&timer);
    std::vector<bench_lap_t> laps(count);
    bench_pass_warm();
    for (auto &lap : laps) {
        lap = bench_time_op(&timer, [&] {
            BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, grid, grid, 1, block, block, 1,
                                                    0, nullptr, params, nullptr));
        });
        std::swap(src, dst);
    }
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        const bool stencil = variant == "stencil2d_kernel";
        for (int i = 0; i < count; ++i) {
            if (stencil) cpu_stencil2d(x.data(), y.data(), n);
            x.swap(y);
        }
        check_buffer(src, x, n, stencil);
        check_buffer(dst, y, n, stencil && count > 1);  // original input survives a single step
    }
    BENCH_TIMING_CHECK(hipFree(src));
    BENCH_TIMING_CHECK(hipFree(dst));
    BENCH_TIMING_CHECK(hipModuleUnload(module));

    save_laps(laps);
    bench_lap_t total{};
    for (auto lap : laps) bench_lap_add(&total, lap);
    char fields[320];
    std::snprintf(fields, sizeof(fields),
                  "\"variant\":\"%s\",\"launch_count\":%d,\"grid_side\":%d,\"block_side\":%d,"
                  "\"vector_add_warmup\":%s,\"verification\":\"%s\"",
                  variant.c_str(), count, grid, block, warm.c_str(),
                  bench_verification_label("both_buffers_v1"));
    bench_emit_iter(variant.c_str(), 0, &total, fields);
    bench_emit_summary(total.gpu_ms);
}
