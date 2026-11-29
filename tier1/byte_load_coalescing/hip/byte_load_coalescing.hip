#include "../../../common_hip/bench_timing.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

extern "C" const unsigned char _binary_byte_load_coalescing_hsaco_start[];

static constexpr char kernel_name[] = "byte_load_coalescing";
static constexpr unsigned wave_size = 64;
static constexpr uint32_t max_stride = 256;
static constexpr uint32_t reads_per_lane = 1024;

[[noreturn]] static void fail(const char *message)
{
    printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", message);
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static uint32_t parameter(const char *name, uint32_t fallback,
                          std::initializer_list<uint32_t> allowed)
{
    const char *value = getenv(name);
    if (!value) return fallback;
    for (uint32_t choice : allowed) {
        if (std::to_string(choice) == value) return choice;
    }
    char message[96];
    snprintf(message, sizeof(message), "Unsupported value for %s", name);
    fail(message);
}

static uint32_t stride_parameter()
{
    const char *value = getenv("BENCH_PARAM_lane_stride_bytes");
    if (!value) return 1;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed > max_stride ||
        (parsed > 2 && parsed % 4 != 0) || std::to_string(parsed) != value) {
        fail("Unsupported value for BENCH_PARAM_lane_stride_bytes");
    }
    return static_cast<uint32_t>(parsed);
}

int main()
{
    const uint32_t waves = parameter("BENCH_PARAM_num_waves", 1, {1, 2, 4, 8, 16});
    uint32_t stride = stride_parameter();
    const unsigned threads = wave_size * waves;

    int device;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties;
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&properties, device));
    const char *arch = properties.gcnArchName;
    if (strncmp(arch, "gfx942", 6) != 0 || (arch[6] != '\0' && arch[6] != ':')) {
        fprintf(stderr, "Detected architecture %s\n", arch);
        fail("byte_load_coalescing requires gfx942");
    }

    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_byte_load_coalescing_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, kernel_name));

    std::vector<uint8_t> input(wave_size * max_stride);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = 1 + ((17 * i + i / 64) % 251);
    }
    uint8_t *d_input;
    uint32_t *d_output;
    const size_t output_bytes = threads * sizeof(uint32_t);
    BENCH_TIMING_CHECK(hipMalloc(&d_input, input.size()));
    if (reinterpret_cast<uintptr_t>(d_input) % 128 != 0) fail("Input base must be 128-byte aligned");
    BENCH_TIMING_CHECK(hipMalloc(&d_output, output_bytes));
    BENCH_TIMING_CHECK(hipMemcpy(d_input, input.data(), input.size(), hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemset(d_output, 0xff, output_bytes));

    uint32_t count = reads_per_lane;
    void *args[] = {&d_input, &d_output, &stride, &count};
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    // Capture the lap here so we can verify every lane before emitting a timing record.
    const bench_lap_t lap = bench_time_op(&timer, [&]() {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, threads, 1, 1, 0, 0,
                                                 args, nullptr));
    });
    bench_timer_destroy(&timer);

    std::vector<uint32_t> output(threads);
    BENCH_TIMING_CHECK(hipMemcpy(output.data(), d_output, output_bytes, hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < threads; ++i) {
        const uint32_t expected = (1 + reads_per_lane) * input[(i % wave_size) * stride];
        if (output[i] != expected) {
            fprintf(stderr, "Thread %u stored %u, expected %u\n", i, output[i], expected);
            fail("Stored result differs from the CPU reference");
        }
    }

    BENCH_TIMING_CHECK(hipFree(d_output));
    BENCH_TIMING_CHECK(hipFree(d_input));
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    char params[256];
    snprintf(params, sizeof(params),
             "\"num_waves\":%u,\"lane_stride_bytes\":%u,\"reads_per_lane\":%u,"
             "\"num_blocks\":1,\"threads_per_block\":%u,"
             "\"verification\":\"full_cpu_v1\"",
             waves, stride, reads_per_lane, threads);
    bench_emit_iter(kernel_name, 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
