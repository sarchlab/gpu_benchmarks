#include "../../../common_hip/bench_timing.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

extern "C" {
extern const unsigned char _binary_sequential_scan_read_hsaco_start[];
extern const unsigned char _binary_sequential_scan_write_hsaco_start[];
}

namespace {
[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "sequential_memory_scan: %s\n", reason);
    std::printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", reason);
    std::exit(EXIT_FAILURE);
}

uint64_t size_bytes() {
    const char *value = std::getenv("BENCH_PARAM_array_bytes");
    if (!value) return 4096;
    constexpr uint64_t sizes[] = {4096,8192,16384,32768,49152,65536,131072,262144,
        524288,1048576,2097152,3145728,4194304,6291456,8388608,16777216,33554432,
        67108864,134217728,201326592,268435456,402653184,536870912,1073741824,
        2147483648ull,4294967296ull};
    for (auto bytes : sizes)
        if (value == std::to_string(bytes)) return bytes;
    fail("unsupported array_bytes");
}

void launch(hipFunction_t fn, void **args) {
    BENCH_TIMING_CHECK(hipModuleLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr));
}
}

int main() {
    uint64_t bytes = size_bytes();
    const uint64_t accesses = bytes / 128;
    const char *arg = std::getenv("BENCH_PARAM_condition");
    const std::string condition = arg ? arg : "after_h2d";
    if (condition != "after_h2d" && condition != "after_read" && condition != "after_read_write")
        fail("unsupported condition");
    int dev;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&dev));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, dev));
    if (std::strncmp(prop.gcnArchName, "gfx942", 6) ||
        (prop.gcnArchName[6] != '\0' && prop.gcnArchName[6] != ':')) fail("requires gfx942");

    hipModule_t reader, writer;
    hipFunction_t read_fn, write_fn;
    BENCH_TIMING_CHECK(hipModuleLoadData(&reader, _binary_sequential_scan_read_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleLoadData(&writer, _binary_sequential_scan_write_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&read_fn, reader, "sequential_scan_read"));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&write_fn, writer, "sequential_scan_write"));
    uint32_t *a, *result, *host;
    uint32_t checks[2] = {UINT32_MAX, UINT32_MAX};
    BENCH_TIMING_CHECK(hipMalloc(&a, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&result, sizeof(checks)));
    BENCH_TIMING_CHECK(hipHostMalloc(&host, bytes, hipHostMallocDefault));
    std::fill_n(host, bytes / sizeof(uint32_t), 1u);
    BENCH_TIMING_CHECK(hipMemcpy(result, checks, sizeof(checks), hipMemcpyHostToDevice));
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    BENCH_TIMING_CHECK(hipMemcpy(a, host, bytes, hipMemcpyHostToDevice));

    uint32_t *prep_slot = result, *target_slot = result + 1;
    void *prep_args[] = {&a, &prep_slot, &bytes};
    void *target_args[] = {&a, &target_slot, &bytes};
    void *write_args[] = {&a, &bytes};
    if (condition != "after_h2d") launch(read_fn, prep_args);
    if (condition == "after_read_write") launch(write_fn, write_args);
    bench_lap_t lap = bench_time_op(&timer, [&] { launch(read_fn, target_args); });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        BENCH_TIMING_CHECK(hipMemcpy(checks, result, sizeof(checks), hipMemcpyDeviceToHost));
        const uint32_t prep_sum = condition == "after_h2d" ? UINT32_MAX : uint32_t(accesses);
        const uint32_t target_sum = uint32_t(accesses * (condition == "after_read_write" ? 2 : 1));
        if (checks[0] != prep_sum || checks[1] != target_sum) fail("incorrect scan checksum");
    }
    char params[384];
    std::snprintf(params, sizeof(params), "\"array_bytes\":%llu,\"num_dwords\":%llu,\"stride_bytes\":128,"
                  "\"condition\":\"%s\",\"vector_add_warmup\":%s,\"verification\":\"%s\"",
                  static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(accesses),
                  condition.c_str(), bench_vector_add_warmup() ? "true" : "false",
                  bench_verification_label("scan_checksums_v1"));
    bench_emit_iter("sequential_scan_read", 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
    BENCH_TIMING_CHECK(hipHostFree(host));
    BENCH_TIMING_CHECK(hipFree(result));
    BENCH_TIMING_CHECK(hipFree(a));
    BENCH_TIMING_CHECK(hipModuleUnload(writer));
    BENCH_TIMING_CHECK(hipModuleUnload(reader));
}
