#include "../../../common_hip/bench_timing.h"
#include "instruction_counts.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" const unsigned char _binary_kernels_hsaco_start[];

int main(int argc, char **argv)
{
    const char *count = std::getenv("BENCH_PARAM_instruction_count");
    if (!count) count = argc == 2 ? argv[1] : "50";
    const char *offset = std::getenv("BENCH_PARAM_entry_offset_bytes");
    if (!offset) offset = "3584";

#define COUNT_STRING(N) #N,
    const char *const counts[] = { IFETCH_COUNTS(COUNT_STRING) };
    bool valid_count = false;
    for (const char *value : counts)
        if (std::strcmp(value, count) == 0) valid_count = true;

    const char *layout = nullptr;
    if (std::strcmp(offset, "3584") == 0) layout = "e00";
    if (std::strcmp(offset, "3072") == 0) layout = "c00";
    if (std::strcmp(offset, "2560") == 0) layout = "a00";
    if (!valid_count || !layout || argc > 2) {
        std::fprintf(stderr, "Unsupported argument: expected a declared instruction count "
                             "and entry_offset_bytes of 3584, 3072 or 2560\n");
        return EXIT_FAILURE;
    }
    const char *warmup = std::getenv("BENCH_PARAM_vector_add_warmup");
    if (!warmup) warmup = "false";
    if (std::strcmp(warmup, "false") != 0 && std::strcmp(warmup, "true") != 0) {
        std::fprintf(stderr, "vector_add_warmup must be true or false\n");
        return EXIT_FAILURE;
    }
    char symbol[32];
    std::snprintf(symbol, sizeof(symbol), "ifetch_%s_n%s", layout, count);

    int device;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, device));
    if (std::strcspn(prop.gcnArchName, ":") != 6 ||
        std::strncmp(prop.gcnArchName, "gfx942", 6) != 0) {
        std::fprintf(stderr, "code_fetch_boundary requires gfx942, found %s\n", prop.gcnArchName);
        return EXIT_FAILURE;
    }
    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_kernels_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, symbol));

    char params[128];
    std::snprintf(params, sizeof(params), "\"instruction_count\":%s,\"entry_offset_bytes\":%s,\"vector_add_warmup\":%s",
                  count, offset, warmup);
    if (std::strcmp(warmup, "true") == 0) bench_warmer_run();
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_lap_t pair = bench_time_op(&timer, [kernel]() {
        for (int launch = 0; launch < 2; ++launch)
            BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, 64, 1, 1,
                                                     0, nullptr, nullptr, nullptr));
    });
    bench_timer_destroy(&timer);
    bench_emit_iter(symbol, 0, &pair, params);
    bench_emit_summary(pair.gpu_ms);
    BENCH_TIMING_CHECK(hipModuleUnload(module));
}
