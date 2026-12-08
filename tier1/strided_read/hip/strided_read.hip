#include "../../../common_hip/bench_timing.h"

#include "buffer_layout.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

extern "C" const unsigned char _binary_strided_read_hsaco_start[];
extern "C" const unsigned char _binary_strided_read_nt_hsaco_start[];

extern "C" const unsigned char _binary_strided_read_buffer_hsaco_start[];
extern "C" const unsigned char _binary_strided_read_buffer_nt_hsaco_start[];

static constexpr char kernel_name[] = "strided_access";
static constexpr unsigned wave_size = 64;
static constexpr size_t load_bytes = sizeof(uint32_t);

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
    std::string message = std::string("Unsupported value for ") + name;
    fail(message.c_str());
}

static uint32_t stride_parameter()
{
    const char *value = getenv("BENCH_PARAM_lane_stride_bytes");
    if (!value) return 4;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    const bool small = parsed <= 256 && parsed % load_bytes == 0;
    const bool large = parsed == 1024 || parsed == 2048 || parsed == 4096 ||
                       parsed == 16384 || parsed == 524288;
    if (end == value || *end != '\0' || (!small && !large) ||
        std::to_string(parsed) != value) {
        fail("Unsupported value for BENCH_PARAM_lane_stride_bytes");
    }
    return static_cast<uint32_t>(parsed);
}

static bool setting(const char *name, const char *default_value, const char *other)
{
    const char *value = getenv(name);
    if (!value || strcmp(value, default_value) == 0) return false;
    if (strcmp(value, other) == 0) return true;
    fail((std::string(name) + " must be " + default_value + " or " + other).c_str());
}

static const void *code_object(bool buffer, bool nt)
{
    if (buffer) return nt ? _binary_strided_read_buffer_nt_hsaco_start
                          : _binary_strided_read_buffer_hsaco_start;
    return nt ? _binary_strided_read_nt_hsaco_start : _binary_strided_read_hsaco_start;
}

static uint32_t input_at(size_t logical_offset)
{
    return 0x9e3779b9u ^ uint32_t(logical_offset / load_bytes);
}

static void initialize_input(uint8_t *input, uint32_t stride, const BufferLayout &layout, size_t span)
{
    if (span <= 63 * 256 + load_bytes) {
        std::vector<uint32_t> data(span / load_bytes);
        for (size_t lane = 0; lane < wave_size; ++lane) {
            const size_t offset = layout.byte_offset(lane);
            data[offset / load_bytes] = input_at(lane * stride);
        }
        BENCH_TIMING_CHECK(hipMemcpy(input, data.data(), span, hipMemcpyHostToDevice));
        return;
    }
    // Populate the touched locations without writing every page in the span.
    for (size_t lane = 0; lane < wave_size; ++lane) {
        const size_t offset = layout.byte_offset(lane);
        const uint32_t value = input_at(lane * stride);
        BENCH_TIMING_CHECK(hipMemcpy(input + offset, &value, load_bytes, hipMemcpyHostToDevice));
    }
}

int main()
{
    const uint32_t waves = parameter("BENCH_PARAM_num_waves", 1, {1, 2, 4, 8, 16});
    const bool nt = setting("BENCH_PARAM_cache_policy", "T", "NT");
    const bool buffer = setting("BENCH_PARAM_load_mode", "global", "buffer");
    const bool cache_swizzle = setting("BENCH_PARAM_cache_swizzle", "off", "on");
    const bool address_swizzle = setting("BENCH_PARAM_address_swizzle", "off", "on");
    if (!buffer && (cache_swizzle || address_swizzle))
        fail("Swizzle controls require buffer load mode");
    uint32_t stride = stride_parameter();
    uint32_t count = parameter("BENCH_PARAM_reads_per_lane", 512, {1, 8, 64, 512});
    const unsigned threads = wave_size * waves;

    int device;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties;
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&properties, device));
    const char *arch = properties.gcnArchName;
    if (strncmp(arch, "gfx942", 6) != 0 || (arch[6] != '\0' && arch[6] != ':')) {
        fprintf(stderr, "Detected architecture %s\n", arch);
        fail("strided_read requires gfx942");
    }

    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, code_object(buffer, nt)));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, kernel_name));

    uint8_t *d_input;
    uint32_t *d_output;
    const auto layout = BufferLayout::from_stride(stride, address_swizzle);
    const size_t span = layout.byte_offset(wave_size - 1) + load_bytes;
    const size_t output_bytes = threads * sizeof(uint32_t);
    BENCH_TIMING_CHECK(hipMalloc(&d_input, span));
    if (reinterpret_cast<uintptr_t>(d_input) % 128 != 0) fail("Input base must be 128-byte aligned");
    BENCH_TIMING_CHECK(hipMalloc(&d_output, output_bytes));
    initialize_input(d_input, stride, layout, span);
    BENCH_TIMING_CHECK(hipMemset(d_output, 0xff, output_bytes));

    const uintptr_t base = reinterpret_cast<uintptr_t>(d_input);
    if (buffer && (base >> 48)) fail("Input address does not fit the gfx942 buffer descriptor");
    BufferDescriptor descriptor = layout.descriptor(base, cache_swizzle);
    uint32_t step = buffer ? layout.lane_index_step : stride;
    void *input_arg = buffer ? static_cast<void *>(&descriptor) : static_cast<void *>(&d_input);
    void *args[] = {input_arg, &d_output, &step, &count};
    const bool warm = setting("BENCH_PARAM_vector_add_warmup", "false", "true");
    if (warm) bench_pass_warm();
    bench_timer_t timer;
    bench_timer_create(&timer);
    const bench_lap_t lap = bench_time_op(&timer, [&]() {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, threads, 1, 1, 0, 0,
                                                 args, nullptr));
    });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        std::vector<uint32_t> output(threads);
        BENCH_TIMING_CHECK(hipMemcpy(output.data(), d_output, output_bytes, hipMemcpyDeviceToHost));
        for (unsigned i = 0; i < threads; ++i) {
            const uint32_t expected = count * input_at((i % wave_size) * static_cast<size_t>(stride));
            if (output[i] != expected) {
                fprintf(stderr, "Thread %u stored %u, expected %u\n", i, output[i], expected);
                fail("Stored result differs from the CPU reference");
            }
        }
    }

    BENCH_TIMING_CHECK(hipFree(d_output));
    BENCH_TIMING_CHECK(hipFree(d_input));
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    char params[512];
    snprintf(params, sizeof(params),
             "\"num_waves\":%u,\"lane_stride_bytes\":%u,\"reads_per_lane\":%u,"
             "\"load_mode\":\"%s\",\"cache_swizzle\":\"%s\",\"address_swizzle\":\"%s\","
             "\"cache_policy\":\"%s\",\"load_width_bytes\":4,\"cache_entry\":\"unprimed\","
             "\"num_blocks\":1,\"threads_per_block\":%u,"
             "\"verification\":\"%s\",\"vector_add_warmup\":%s",
             waves, stride, count, buffer ? "buffer" : "global",
             cache_swizzle ? "on" : "off", address_swizzle ? "on" : "off", nt ? "NT" : "T", threads, bench_verification_label("full_cpu_v1"), warm ? "true" : "false");
    bench_emit_iter(kernel_name, 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
