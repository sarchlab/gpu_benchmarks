#include "../../../common_hip/bench_timing.h"

#include "store_layout.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

extern "C" const unsigned char _binary_strided_store_hsaco_start[];
extern "C" const unsigned char _binary_strided_store_nt_hsaco_start[];

static constexpr char kernel_name[] = "strided_store";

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
    fail((std::string("Unsupported value for ") + name).c_str());
}

static uint32_t stride_parameter()
{
    const char *value = getenv("BENCH_PARAM_lane_stride_bytes");
    if (!value) return 4;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || !supported_stride(parsed) ||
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

int main()
{
    const uint32_t waves = parameter("BENCH_PARAM_num_waves", 1, {1, 2, 4, 8, 16});
    const bool nt = setting("BENCH_PARAM_cache_policy", "T", "NT");
    const bool private_waves = setting("BENCH_PARAM_wave_layout", "shared", "private");
    uint32_t stride = stride_parameter();
    uint32_t count = parameter("BENCH_PARAM_writes_per_lane", 512, {1, 8, 64, 512});
    const unsigned threads = wave_size * waves;
    const StoreLayout layout{stride, waves, private_waves};
    uint32_t pitch = layout.pitch();

    int device;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties;
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&properties, device));
    const char *arch = properties.gcnArchName;
    if (strncmp(arch, "gfx942", 6) != 0 || (arch[6] != '\0' && arch[6] != ':')) {
        fprintf(stderr, "Detected architecture %s\n", arch);
        fail("strided_store requires gfx942");
    }

    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, nt ? _binary_strided_store_nt_hsaco_start
                                                     : _binary_strided_store_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, kernel_name));

    uint8_t *d_data;
    const size_t bytes = layout.bytes();
    BENCH_TIMING_CHECK(hipMalloc(&d_data, bytes));
    if (reinterpret_cast<uintptr_t>(d_data) % line_bytes != 0) fail("Data base must be 128-byte aligned");

    // Shared waves store to the addresses of wave zero.
    const uint32_t regions = private_waves ? waves : 1;
    if (layout.checks_every_word()) {
        BENCH_TIMING_CHECK(hipMemset(d_data, 0xff, bytes));
    } else {
        for (uint32_t wave = 0; wave < regions; ++wave) {
            for (uint32_t lane = 0; lane < wave_size; ++lane) {
                BENCH_TIMING_CHECK(hipMemcpy(d_data + layout.offset(wave, lane), &fill_word,
                                             store_bytes, hipMemcpyHostToDevice));
            }
        }
    }

    void *args[] = {&d_data, &stride, &pitch, &count};
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    const bench_lap_t lap = bench_time_op(&timer, [&]() {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, threads, 1, 1, 0, 0,
                                                 args, nullptr));
    });
    bench_timer_destroy(&timer);

    if (layout.checks_every_word()) {
        std::vector<uint32_t> words(bytes / store_bytes);
        BENCH_TIMING_CHECK(hipMemcpy(words.data(), d_data, bytes, hipMemcpyDeviceToHost));
        const ptrdiff_t wrong = first_wrong_word(layout, count, words.data());
        if (wrong >= 0) {
            fprintf(stderr, "Byte offset %td holds 0x%08x\n", wrong * ptrdiff_t(store_bytes),
                    words[wrong]);
            fail("Memory contents differ from the CPU reference");
        }
    } else {
        for (uint32_t wave = 0; wave < regions; ++wave) {
            for (uint32_t lane = 0; lane < wave_size; ++lane) {
                uint32_t value;
                BENCH_TIMING_CHECK(hipMemcpy(&value, d_data + layout.offset(wave, lane),
                                             store_bytes, hipMemcpyDeviceToHost));
                if (!final_value_ok(layout, lane, count, value)) {
                    fprintf(stderr, "Wave %u lane %u holds 0x%08x\n", wave, lane, value);
                    fail("Memory contents differ from the CPU reference");
                }
            }
        }
    }

    BENCH_TIMING_CHECK(hipFree(d_data));
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    char params[512];
    snprintf(params, sizeof(params),
             "\"num_waves\":%u,\"lane_stride_bytes\":%u,\"writes_per_lane\":%u,"
             "\"wave_layout\":\"%s\",\"cache_policy\":\"%s\",\"wave_pitch_bytes\":%u,"
             "\"store_width_bytes\":4,\"cache_entry\":\"unprimed\","
             "\"num_blocks\":1,\"threads_per_block\":%u,"
             "\"verification\":\"%s\"",
             waves, stride, count, private_waves ? "private" : "shared", nt ? "NT" : "T", pitch,
             threads, layout.checks_every_word() ? "full_cpu_v1" : "stored_dwords_cpu_v1");
    bench_emit_iter(kernel_name, 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
