#include "../../../common_hip/gfx942_fetch_host.h"
#include "instruction_counts.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" const unsigned char _binary_kernels_hsaco_start[];

int main(int argc, char **argv)
{
    const char *count = std::getenv("BENCH_PARAM_body_instructions");
    if (!count) count = argc == 2 ? argv[1] : "1";
    const char *offset = std::getenv("BENCH_PARAM_body_offset_bytes");
    if (!offset) offset = "3584";

#define COUNT_STRING(N) #N,
    const char *const counts[] = { LOOP_COUNTS(COUNT_STRING) };
    bool valid_count = false;
    for (const char *value : counts)
        if (std::strcmp(value, count) == 0) valid_count = true;

    const char *layout = fetch_layout(offset);
    if (!valid_count || !layout || argc > 2) {
        std::fprintf(stderr, "Unsupported argument: expected a declared instruction count "
                             "and body_offset_bytes of 3584, 3072 or 2560\n");
        return EXIT_FAILURE;
    }
    const char *trips = std::getenv("BENCH_PARAM_iterations");
    if (!trips) trips = "100";
    if (std::strcmp(trips, "100") != 0 && std::strcmp(trips, "1000") != 0) {
        std::fprintf(stderr, "iterations must be 100 or 1000\n");
        return EXIT_FAILURE;
    }
    int iterations = std::atoi(trips);
    bool warmup = fetch_warmup_enabled();
    char symbol[32];
    std::snprintf(symbol, sizeof(symbol), "ifetch_loop_%s_n%s", layout, count);

    hipModule_t module;
    hipFunction_t kernel = fetch_load_kernel(_binary_kernels_hsaco_start, symbol, &module);

    // Disjoint results verify that both dispatches executed the entire loop.
    // Initialize via H2D copy so no GPU initialization kernel precedes the pair.
    constexpr int lanes = 64;
    uint32_t result[2 * lanes];
    for (auto &value : result) value = UINT32_MAX;
    uint32_t *device_result;
    BENCH_TIMING_CHECK(hipMalloc(&device_result, sizeof(result)));
    BENCH_TIMING_CHECK(hipMemcpy(device_result, result, sizeof(result), hipMemcpyHostToDevice));
    bench_lap_t pair = fetch_time_pair(warmup, [&](int dispatch) {
        uint32_t *output = device_result + dispatch * lanes;
        void *args[] = {&output, &iterations};
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, lanes, 1, 1,
                                                 0, nullptr, args, nullptr));
    });
    BENCH_TIMING_CHECK(hipMemcpy(result, device_result, sizeof(result), hipMemcpyDeviceToHost));
    BENCH_TIMING_CHECK(hipFree(device_result));
    BENCH_TIMING_CHECK(hipModuleUnload(module));

    unsigned adds_to_v0 = (std::atoi(count) + 7) / 8;
    for (int i = 0; i < 2 * lanes; ++i) {
        uint32_t expected = i % lanes + iterations * adds_to_v0;
        if (result[i] != expected) {
            std::fprintf(stderr, "Dispatch %d lane %d expected %u, read %u\n",
                         i / lanes + 1, i % lanes, expected, result[i]);
            return EXIT_FAILURE;
        }
    }
    char params[160];
    std::snprintf(params, sizeof(params),
                  "\"body_instructions\":%s,\"body_offset_bytes\":%s,\"iterations\":%d,\"vector_add_warmup\":%s",
                  count, offset, iterations, warmup ? "true" : "false");
    bench_emit_iter(symbol, 0, &pair, params);
    bench_emit_summary(pair.gpu_ms);
}
