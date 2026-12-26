#include "../../../common_hip/cdna_arch.h"
#include "../../../common_hip/bench_timing.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

extern "C" const unsigned char _binary_grouped_memory_access_hsaco_start[];

constexpr uint32_t lanes = 64;
constexpr uint32_t words_per_line = 128 / sizeof(uint32_t);
constexpr uint32_t ring_lines = 4096;

static uint32_t word_index(uint32_t group, uint32_t slot, uint32_t group_stride,
                           uint32_t instruction_stride)
{
    const uint32_t ring_bytes = ring_lines * words_per_line * sizeof(uint32_t);
    return ((group * group_stride + slot * instruction_stride) % ring_bytes) / sizeof(uint32_t);
}

[[noreturn]] static void fail(const std::string &message)
{
    fprintf(stderr, "%s\n", message.c_str());
    printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n",
           message.c_str());
    exit(EXIT_FAILURE);
}

static std::string parameter(const char *name, const char *fallback,
                             std::initializer_list<const char *> allowed)
{
    const std::string env_name = std::string("BENCH_PARAM_") + name;
    const char *value = getenv(env_name.c_str());
    if (!value) return fallback;
    for (const char *choice : allowed) {
        if (strcmp(choice, value) == 0) return choice;
    }
    fail("Unsupported value for " + env_name);
}

int main()
{
    uint32_t groups = std::stoul(parameter("num_groups", "64", {"64", "128", "256", "512"}));
    const uint32_t k = std::stoul(parameter(
        "ops_per_group", "1", {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
                               "11", "12", "13", "14", "15", "16", "32", "64"}));
    const std::string operation = parameter("operation", "load", {"load", "store"});
    uint32_t instruction_stride = std::stoul(parameter("instruction_stride_bytes", "128",
                                                       {"0", "4", "8", "16", "128"}));
    uint32_t group_stride = std::stoul(parameter("group_stride_bytes", "8192", {"0", "8192"}));
    const bool load = operation == "load";
    const bool warm = parameter("vector_add_warmup", "false", {"true", "false"}) == "true";

    int device;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties;
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&properties, device));
    const char *arch = properties.gcnArchName;
    if (!bench_cdna_arch(arch))
        fail("grouped_memory_access requires gfx942 or gfx950");

    const std::string kernel_name = "vmem_" + operation + "_k" + std::to_string(k);
    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_grouped_memory_access_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, kernel_name.c_str()));

    std::vector<uint32_t> data(ring_lines * words_per_line, UINT32_MAX);
    std::vector<uint32_t> output(load ? k * lanes : 0);
    uint32_t *d_data = nullptr, *d_output = nullptr;
    const size_t data_bytes = data.size() * sizeof(uint32_t);
    BENCH_TIMING_CHECK(hipMalloc(&d_data, data_bytes));
    if (reinterpret_cast<uintptr_t>(d_data) % 128) fail("Data base must be line aligned");
    if (load) {
        for (size_t i = 0; i < data.size(); ++i) data[i] = i + 1;
        BENCH_TIMING_CHECK(hipMalloc(&d_output, output.size() * sizeof(uint32_t)));
        BENCH_TIMING_CHECK(hipMemset(d_output, 0xff, output.size() * sizeof(uint32_t)));
    }
    BENCH_TIMING_CHECK(hipMemcpy(d_data, data.data(), data_bytes, hipMemcpyHostToDevice));

    void *args[] = {&d_data, &d_output, &groups, &instruction_stride, &group_stride};
    bench_timer_t timer;
    bench_timer_create(&timer);
    if (warm) bench_pass_warm();
    const bench_lap_t lap = bench_time_op(&timer, [&]() {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, lanes, 1, 1,
                                                 0, 0, args, nullptr));
    });
    bench_timer_destroy(&timer);

    if (load) {
        if (bench_cpu_verify()) {
            BENCH_TIMING_CHECK(hipMemcpy(output.data(), d_output, output.size() * sizeof(uint32_t),
                                         hipMemcpyDeviceToHost));
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                for (uint32_t j = 0; j < k; ++j) {
                    const auto want = data[word_index(groups - 1, j, group_stride, instruction_stride)];
                    if (output[lane * k + j] != want) fail("Read result mismatch at lane " +
                        std::to_string(lane) + ", slot " + std::to_string(j));
                }
            }
        }
        BENCH_TIMING_CHECK(hipFree(d_output));
    } else if (bench_cpu_verify()) {
        // Simulate the specified address sequence independently of the assembly
        // and check all words, including untouched padding in each line.
        for (uint32_t n = 0; n < groups; ++n) {
            for (uint32_t j = 0; j < k; ++j) {
                data[word_index(n, j, group_stride, instruction_stride)] = n + 1;
            }
        }
        std::vector<uint32_t> actual(data.size());
        BENCH_TIMING_CHECK(hipMemcpy(actual.data(), d_data, data_bytes, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < actual.size(); ++i)
            if (actual[i] != data[i]) fail("Store result mismatch at dword " + std::to_string(i));
    }
    BENCH_TIMING_CHECK(hipFree(d_data));
    BENCH_TIMING_CHECK(hipModuleUnload(module));

    char params[256];
    snprintf(params, sizeof(params),
             "\"num_groups\":%u,\"ops_per_group\":%u,\"operation\":\"%s\", "
             "\"instruction_stride_bytes\":%u,\"group_stride_bytes\":%u,"
             "\"num_blocks\":1,\"threads_per_block\":64",
             groups, k, operation.c_str(), instruction_stride, group_stride);
    bench_emit_iter(kernel_name.c_str(), 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
