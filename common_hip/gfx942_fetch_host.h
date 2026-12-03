#pragma once

#include "bench_timing.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// Both fetch experiments use the same three placements and dispatch protocol.
static inline const char *fetch_layout(const char *offset)
{
    if (std::strcmp(offset, "3584") == 0) return "e00";
    if (std::strcmp(offset, "3072") == 0) return "c00";
    if (std::strcmp(offset, "2560") == 0) return "a00";
    return nullptr;
}

static inline bool fetch_warmup_enabled()
{
    const char *value = std::getenv("BENCH_PARAM_vector_add_warmup");
    if (!value || std::strcmp(value, "false") == 0) return false;
    if (std::strcmp(value, "true") == 0) return true;
    std::fprintf(stderr, "vector_add_warmup must be true or false\n");
    std::exit(EXIT_FAILURE);
}

static inline hipFunction_t fetch_load_kernel(const unsigned char *image, const char *symbol,
                                               hipModule_t *module)
{
    int device;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, device));
    if (std::strcspn(prop.gcnArchName, ":") != 6 ||
        std::strncmp(prop.gcnArchName, "gfx942", 6) != 0) {
        std::fprintf(stderr, "%s requires gfx942, found %s\n", symbol, prop.gcnArchName);
        std::exit(EXIT_FAILURE);
    }
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(module, image));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, *module, symbol));
    return kernel;
}

template <typename Launch>
static inline bench_lap_t fetch_time_pair(bool warmup, Launch launch)
{
    if (warmup) bench_warmer_run();
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_lap_t pair = bench_time_op(&timer, [&]() {
        launch(0);
        launch(1);
    });
    bench_timer_destroy(&timer);
    return pair;
}
