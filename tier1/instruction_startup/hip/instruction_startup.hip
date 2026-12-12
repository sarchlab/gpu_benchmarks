#include "../../../common_hip/bench_timing.h"

extern "C" const unsigned char _binary_instruction_startup_hsaco_start[];

namespace {
constexpr const char *target_symbol = "instruction_startup_target";

[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "instruction_startup: %s\n", reason);
    std::exit(EXIT_FAILURE);
}

const char *conditioner_symbol(const char *conditioner) {
    if (!std::strcmp(conditioner, "same_pc")) return target_symbol;
    if (!std::strcmp(conditioner, "same_region")) return "instruction_startup_same_region";
    if (!std::strcmp(conditioner, "different_region")) return "instruction_startup_different_region";
    fail("unsupported conditioner");
}

unsigned diagnostic_grid(int argc, char **argv) {
    if (argc == 1) return 1;
    if (argc != 3 || std::strcmp(argv[1], "--conditioner-workgroups"))
        fail("usage: instruction_startup [--conditioner-workgroups N]");
    char *end = nullptr;
    const unsigned long workgroups = std::strtoul(argv[2], &end, 10);
    if (end == argv[2] || *end || workgroups == 0 || workgroups > 4096)
        fail("conditioner workgroups must be 1 through 4096");
    return static_cast<unsigned>(workgroups);
}

hipFunction_t find_function(hipModule_t module, const char *name) {
    hipFunction_t function;
    BENCH_TIMING_CHECK(hipModuleGetFunction(&function, module, name));
    return function;
}

void launch(hipFunction_t function, unsigned workgroups) {
    BENCH_TIMING_CHECK(hipModuleLaunchKernel(function, workgroups, 1, 1, 64, 1, 1,
                                           0, nullptr, nullptr, nullptr));
}
}

int main(int argc, char **argv) {
    const unsigned workgroups = diagnostic_grid(argc, argv);
    const char *conditioner = std::getenv("BENCH_PARAM_conditioner");
    if (!conditioner) conditioner = "same_pc";
    const char *setup_symbol = conditioner_symbol(conditioner);

    int device;
    hipDeviceProp_t properties;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&properties, device));
    if (std::strncmp(properties.gcnArchName, "gfx942", 6) ||
        (properties.gcnArchName[6] != '\0' && properties.gcnArchName[6] != ':'))
        fail("requires gfx942");

    hipModule_t module;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_instruction_startup_hsaco_start));
    const hipFunction_t setup = find_function(module, setup_symbol);
    const hipFunction_t target = find_function(module, target_symbol);
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    const bench_lap_t pair = bench_time_op(&timer, [&] {
        launch(setup, workgroups);
        launch(target, 1);
    });
    bench_timer_destroy(&timer);

    // Only raw kernel trace can resolve the two dispatches when both have
    // the same symbol. The event bracket surrounds both dispatches.
    char params[256];
    std::snprintf(params, sizeof(params),
                  "\"conditioner\":\"%s\",\"conditioner_workgroups\":%u,"
                  "\"vector_add_warmup\":%s,\"timing_scope\":\"conditioner_and_target\"",
                  conditioner, workgroups, bench_vector_add_warmup() ? "true" : "false");
    bench_emit_iter("instruction_startup_pair", 0, &pair, params);
    bench_emit_summary(pair.gpu_ms);
    BENCH_TIMING_CHECK(hipModuleUnload(module));
}
