#include "../../../common_hip/bench_timing.h"
#include "layout.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
extern const unsigned char _binary_global_memory_read_hsaco_start[];
extern const unsigned char _binary_global_memory_write_hsaco_start[];
extern const unsigned char _binary_global_memory_control_read_hsaco_start[];
extern const unsigned char _binary_global_memory_control_write_hsaco_start[];
}

struct Operation {
    const char *name;
    const char *symbol;
    const unsigned char *image;
    bool read_path;
    bool writes_payload;
    bool touches_payload;
};
constexpr Operation operations[] = {
    {"read", "global_memory_read", _binary_global_memory_read_hsaco_start, true, false, true},
    {"write", "global_memory_write", _binary_global_memory_write_hsaco_start, false, true, true},
    {"control_read", "global_memory_control_read", _binary_global_memory_control_read_hsaco_start, true, false, false},
    {"control_write", "global_memory_control_write", _binary_global_memory_control_write_hsaco_start, false, false, false}
};

[[noreturn]] static void fail(const char *message)
{
    std::fprintf(stderr, "%s\n", message);
    std::printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", message);
    std::exit(EXIT_FAILURE);
}

static const char *setting(const char *name, const char *fallback)
{
    const char *value = std::getenv(name);
    return value ? value : fallback;
}

static const Operation &parse_operation()
{
    const char *name = setting("BENCH_PARAM_operation", "write");
    for (const auto &op : operations) {
        if (std::strcmp(name, op.name) == 0) return op;
    }
    fail("Unsupported operation");
}

static uint32_t parse_size()
{
    const char *text = setting("BENCH_PARAM_payload_bytes", "65536");
    for (auto size : payload_sizes) {
        if (std::to_string(size) == text) return size;
    }
    fail("Unsupported payload_bytes");
}

static uint32_t fixed_groups(const char *grid)
{
    if (std::strcmp(grid, "fixed8") == 0) return 8;
    if (std::strcmp(grid, "fixed64") == 0) return 64;
    if (std::strcmp(grid, "fixed256") == 0) return 256;
    if (std::strcmp(grid, "cfd5") == 0) return 0;
    fail("Unsupported grid");
}

int main()
{
    const Operation &op = parse_operation();
    const uint32_t bytes = parse_size();
    const char *grid = setting("BENCH_PARAM_grid", "fixed8");
    Geometry g = geometry(bytes, fixed_groups(grid));

    int device;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx942", 6) != 0 ||
        (prop.gcnArchName[6] != 0 && prop.gcnArchName[6] != ':')) {
        fail("global_memory_concurrency requires gfx942");
    }

    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, op.image));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, op.symbol));

    uint32_t *data, *status;
    std::vector<uint32_t> payload(g.words, untouched);
    std::vector<uint32_t> checks(g.groups * words_per_status_line, untouched);
    if (op.read_path) {
        for (uint32_t i = 0; i < g.words; ++i) payload[i] = pattern(i);
    }
    BENCH_TIMING_CHECK(hipMalloc(&data, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&status, checks.size() * sizeof(uint32_t)));
    if ((reinterpret_cast<uintptr_t>(data) | reinterpret_cast<uintptr_t>(status)) % 128 != 0) {
        fail("Payload and status must be 128-byte aligned");
    }
    BENCH_TIMING_CHECK(hipMemcpy(data, payload.data(), bytes, hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemcpy(status, checks.data(), checks.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

    void *args[] = {&data, &status, &g.words, &g.first_limit, &g.step_words};
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    const auto lap = bench_time_op(&timer, [&]() {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, g.groups, 1, 1, threads_per_group, 1, 1,
                                                0, 0, args, nullptr));
    });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        BENCH_TIMING_CHECK(hipMemcpy(payload.data(), data, bytes, hipMemcpyDeviceToHost));
        BENCH_TIMING_CHECK(hipMemcpy(checks.data(), status, checks.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
        for (uint32_t i = 0; i < g.words; ++i) {
            const uint32_t expected = op.read_path || op.writes_payload ? pattern(i) : untouched;
            if (payload[i] != expected) fail("Payload mismatch");
        }
        for (size_t i = 0; i < checks.size(); ++i) {
            const uint32_t expected = i % words_per_status_line < waves_per_group ? 0 : untouched;
            if (checks[i] != expected) fail("Wave read check, completion or status padding mismatch");
        }
    }
    BENCH_TIMING_CHECK(hipFree(status));
    BENCH_TIMING_CHECK(hipFree(data));
    BENCH_TIMING_CHECK(hipModuleUnload(module));

    char params[640];
    std::snprintf(params, sizeof(params),
                  "\"payload_bytes\":%u,\"grid\":\"%s\",\"operation\":\"%s\","
                  "\"num_blocks\":%u,\"payload_active_blocks\":%u,\"threads_per_block\":%u,"
                  "\"first_limit_words\":%u,\"step_words\":%u,\"issued_payload_bytes\":%u,"
                  "\"status_bytes_written\":%u,\"verification\":\"%s\"",
                  bytes, grid, op.name, g.groups, g.active_groups(), threads_per_group, g.first_limit,
                  g.step_words, op.touches_payload ? bytes : 0, g.groups * waves_per_group * 4, bench_verification_label("full_cpu_and_wave_v1"));
    bench_emit_iter(op.symbol, 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
