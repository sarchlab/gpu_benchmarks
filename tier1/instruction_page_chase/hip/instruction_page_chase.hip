#include "../../instruction_pointer_chase/hip/chase_runner.h"
#include "case_parameters.h"

#include <string>

extern "C" const unsigned char _binary_instruction_page_chase_hsaco_start[];

namespace {
[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "instruction_page_chase: %s\n", reason);
    std::exit(EXIT_FAILURE);
}

template <std::size_t N>
unsigned parameter(const char *name, const unsigned (&valid)[N]) {
    const char *value = std::getenv(name);
    if (!value) return valid[0];
    for (unsigned allowed : valid)
        if (value == std::to_string(allowed)) return allowed;
    fail(name);
}
}

int main() {
    const unsigned regions = parameter("BENCH_PARAM_code_regions", valid_regions);
    const unsigned spacing = parameter("BENCH_PARAM_region_spacing_bytes", valid_spacings);
    const unsigned passes = parameter("BENCH_PARAM_passes", valid_passes);
    const std::string symbol = "instruction_page_chase_" + std::to_string(regions) +
                               "_" + std::to_string(spacing);

    int device;
    hipDeviceProp_t properties;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&properties, device));
    if (std::strncmp(properties.gcnArchName, "gfx942", 6) ||
        (properties.gcnArchName[6] != '\0' && properties.gcnArchName[6] != ':'))
        fail("requires gfx942");

    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_instruction_page_chase_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, symbol.c_str()));
    const instruction_chase_result result = run_instruction_chase(kernel, passes);
    if (bench_cpu_verify() && result.visited != node_count * passes)
        fail("chase visited the wrong number of targets");

    char params[320];
    std::snprintf(params, sizeof(params),
                  "\"code_regions\":%u,\"region_spacing_bytes\":%u,\"passes\":%u,"
                  "\"target_blocks\":%u,\"hops\":%u,\"vector_add_warmup\":%s,"
                  "\"verification\":\"%s\"",
                  regions, spacing, passes, node_count, node_count * passes,
                  bench_vector_add_warmup() ? "true" : "false",
                  bench_verification_label("visited_targets_v1"));
    bench_emit_iter(symbol.c_str(), 0, &result.lap, params);
    bench_emit_summary(result.lap.gpu_ms);
    BENCH_TIMING_CHECK(hipModuleUnload(module));
}
