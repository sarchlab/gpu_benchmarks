#include "../../../common_hip/gfx942_fetch_host.h"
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

    const char *layout = fetch_layout(offset);
    if (!valid_count || !layout || argc > 2) {
        std::fprintf(stderr, "Unsupported argument: expected a declared instruction count "
                             "and entry_offset_bytes of 3584, 3072 or 2560\n");
        return EXIT_FAILURE;
    }
    bool warmup = fetch_warmup_enabled();
    char symbol[32];
    std::snprintf(symbol, sizeof(symbol), "ifetch_%s_n%s", layout, count);

    hipModule_t module;
    hipFunction_t kernel = fetch_load_kernel(_binary_kernels_hsaco_start, symbol, &module);

    char params[128];
    std::snprintf(params, sizeof(params), "\"instruction_count\":%s,\"entry_offset_bytes\":%s,\"vector_add_warmup\":%s",
                  count, offset, warmup ? "true" : "false");
    bench_lap_t pair = fetch_time_pair(warmup, [kernel](int) {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, 64, 1, 1,
                                                 0, nullptr, nullptr, nullptr));
    });
    bench_emit_iter(symbol, 0, &pair, params);
    bench_emit_summary(pair.gpu_ms);
    BENCH_TIMING_CHECK(hipModuleUnload(module));
}
