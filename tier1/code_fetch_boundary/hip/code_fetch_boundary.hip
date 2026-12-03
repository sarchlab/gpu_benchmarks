#include "../../../common_hip/bench_timing.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" const unsigned char _binary_kernels_hsaco_start[];

int main(int argc, char **argv)
{
    const char *offset = std::getenv("BENCH_PARAM_entry_offset_bytes");
    if (!offset) offset = argc == 2 ? argv[1] : "1024";
    const char *symbol = nullptr;
    if (std::strcmp(offset, "1024") == 0) symbol = "ifetch_400";
    if (std::strcmp(offset, "3072") == 0) symbol = "ifetch_c00";
    if (std::strcmp(offset, "3584") == 0) symbol = "ifetch_e00";
    if (!symbol || argc > 2) {
        std::fprintf(stderr, "Usage: code_fetch_boundary [1024|3072|3584]\n");
        return EXIT_FAILURE;
    }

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
    std::snprintf(params, sizeof(params), "\"entry_offset_bytes\":%s,\"vector_add_warmup\":%s",
                  offset, bench_vector_add_warmup() ? "true" : "false");
    double pair_ms = bench_run_once(symbol, params, [kernel]() {
        for (int launch = 0; launch < 2; ++launch)
            BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, 64, 1, 1,
                                                     0, nullptr, nullptr, nullptr));
    });
    bench_emit_summary(pair_ms);
    BENCH_TIMING_CHECK(hipModuleUnload(module));
}
