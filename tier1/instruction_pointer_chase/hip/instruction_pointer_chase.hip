#include "../../../common_hip/bench_timing.h"
#include "case_parameters.h"

#include <cstdint>
#include <string>

extern "C" const unsigned char _binary_instruction_pointer_chase_hsaco_start[];

namespace {
[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "instruction_pointer_chase: %s\n", reason);
    std::printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", reason);
    std::exit(EXIT_FAILURE);
}

template <std::size_t N>
unsigned size_parameter(const char *name, const unsigned (&valid)[N], unsigned default_value) {
    const char *value = std::getenv(name);
    if (!value) return default_value;
    for (unsigned allowed : valid)
        if (value == std::to_string(allowed)) return allowed;
    fail(name);
}

std::string order_parameter() {
    const char *value = std::getenv("BENCH_PARAM_target_order");
    if (!value) return default_order;
    for (const char *allowed : valid_orders)
        if (std::strcmp(value, allowed) == 0) return allowed;
    fail("unsupported target_order");
}

void check_device() {
    int device;
    hipDeviceProp_t props;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&props, device));
    if (std::strncmp(props.gcnArchName, "gfx942", 6) ||
        (props.gcnArchName[6] != '\0' && props.gcnArchName[6] != ':'))
        fail("requires gfx942");
}

hipFunction_t find_function(hipModule_t module, const char *name) {
    hipFunction_t function;
    BENCH_TIMING_CHECK(hipModuleGetFunction(&function, module, name));
    return function;
}

void launch(hipFunction_t function, void **args = nullptr) {
    BENCH_TIMING_CHECK(hipModuleLaunchKernel(function, 1, 1, 1, 64, 1, 1,
                                           0, nullptr, args, nullptr));
}

void run_first_issue_probe(hipModule_t module, bool invalidate) {
    const hipFunction_t probe = find_function(module, "instruction_fetch_probe");
    const hipFunction_t condition = find_function(
        module, invalidate ? "instruction_fetch_invalidate" : "instruction_fetch_control");
    bench_pass_warm();
    launch(probe);
    launch(condition);
    launch(probe);
    BENCH_TIMING_CHECK(hipStreamSynchronize(nullptr));
}

void run_chase(hipModule_t module, const std::string &symbol, unsigned blocks, unsigned passes,
               const std::string &order) {
    const hipFunction_t chase = find_function(module, symbol.c_str());
    uint32_t *output;
    BENCH_TIMING_CHECK(hipMalloc(&output, sizeof(uint32_t)));
    uint32_t count = 0;
    BENCH_TIMING_CHECK(hipMemcpy(output, &count, sizeof(count), hipMemcpyHostToDevice));

    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    void *args[] = {&output, &passes};
    const bench_lap_t lap = bench_time_op(&timer, [&] { launch(chase, args); });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        BENCH_TIMING_CHECK(hipMemcpy(&count, output, sizeof(count), hipMemcpyDeviceToHost));
        if (count != blocks * passes) fail("chase visited the wrong number of targets");
    }
    char params[320];
    std::snprintf(params, sizeof(params),
                  "\"target_blocks\":%u,\"code_span_bytes\":%u,\"target_order\":\"%s\","
                  "\"passes\":%u,\"hops\":%u,\"vector_add_warmup\":%s,\"verification\":\"%s\"",
                  blocks, blocks * node_bytes, order.c_str(), passes, blocks * passes,
                  bench_vector_add_warmup() ? "true" : "false",
                  bench_verification_label("visited_targets_v1"));
    bench_emit_iter(symbol.c_str(), 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
    BENCH_TIMING_CHECK(hipFree(output));
}
}

int main(int argc, char **argv) {
    const bool probe = argc == 3 && std::strcmp(argv[1], "--first-issue") == 0;
    if (probe && std::strcmp(argv[2], "control") && std::strcmp(argv[2], "invalidate"))
        fail("--first-issue requires control or invalidate");
    const unsigned blocks = size_parameter("BENCH_PARAM_target_blocks", valid_blocks, default_blocks);
    const unsigned passes = size_parameter("BENCH_PARAM_passes", valid_passes, default_passes);
    const std::string order = order_parameter();
    const std::string symbol = "instruction_pointer_chase_" + std::to_string(blocks) + "_" + order;

    check_device();
    hipModule_t module;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_instruction_pointer_chase_hsaco_start));
    if (probe)
        run_first_issue_probe(module, std::strcmp(argv[2], "invalidate") == 0);
    else
        run_chase(module, symbol, blocks, passes, order);
    BENCH_TIMING_CHECK(hipModuleUnload(module));
}
