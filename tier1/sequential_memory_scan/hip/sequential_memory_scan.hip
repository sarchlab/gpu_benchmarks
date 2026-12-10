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
    const bool write_b = condition == "after_read_write_b";
    const bool copy_a = condition == "after_read_h2d_a";
    const bool copy_b = condition == "after_read_h2d_b";
    const bool use_b = write_b || copy_b;
    if (condition != "after_h2d" && condition != "after_read" && condition != "after_read_write" &&
        !use_b && !copy_a)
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
    uint64_t b_bytes = 1u << 20;
    const uint64_t host_bytes = use_b ? std::max(bytes, b_bytes) : bytes;
    uint32_t *a, *result, *host, *b = nullptr, *twos = nullptr;
    uint32_t checks[2] = {UINT32_MAX, UINT32_MAX};
    BENCH_TIMING_CHECK(hipMalloc(&a, bytes));
    if (use_b) BENCH_TIMING_CHECK(hipMalloc(&b, b_bytes));
    BENCH_TIMING_CHECK(hipMalloc(&result, sizeof(checks)));
    BENCH_TIMING_CHECK(hipHostMalloc(&host, host_bytes, hipHostMallocDefault));
    std::fill_n(host, host_bytes / sizeof(uint32_t), 1u);
    // Prepare the overwrite before warming so no CPU fill separates the reads.
    if (copy_a || copy_b) {
        const uint64_t copy_bytes = copy_a ? bytes : b_bytes;
        BENCH_TIMING_CHECK(hipHostMalloc(&twos, copy_bytes, hipHostMallocDefault));
        std::fill_n(twos, copy_bytes / sizeof(uint32_t), 2u);
    }
    BENCH_TIMING_CHECK(hipMemcpy(result, checks, sizeof(checks), hipMemcpyHostToDevice));
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    BENCH_TIMING_CHECK(hipMemcpy(a, host, bytes, hipMemcpyHostToDevice));

    if (use_b) BENCH_TIMING_CHECK(hipMemcpy(b, host, b_bytes, hipMemcpyHostToDevice));

    uint32_t *prep_slot = result, *target_slot = result + 1;
    void *prep_args[] = {&a, &prep_slot, &bytes};
    void *target_args[] = {&a, &target_slot, &bytes};
    void *write_args[] = {write_b ? &b : &a, write_b ? &b_bytes : &bytes};
    if (condition != "after_h2d") launch(read_fn, prep_args);
    if (condition == "after_read_write" || write_b) launch(write_fn, write_args);
    if (copy_a) BENCH_TIMING_CHECK(hipMemcpy(a, twos, bytes, hipMemcpyHostToDevice));
    if (copy_b) BENCH_TIMING_CHECK(hipMemcpy(b, twos, b_bytes, hipMemcpyHostToDevice));
    bench_lap_t lap = bench_time_op(&timer, [&] { launch(read_fn, target_args); });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        BENCH_TIMING_CHECK(hipMemcpy(checks, result, sizeof(checks), hipMemcpyDeviceToHost));
        const uint32_t prep_sum = condition == "after_h2d" ? UINT32_MAX : uint32_t(accesses);
        const uint32_t target_sum = uint32_t(accesses * (condition == "after_read_write" || copy_a ? 2 : 1));
        if (checks[0] != prep_sum || checks[1] != target_sum) fail("incorrect scan checksum");
        if (use_b) {
            BENCH_TIMING_CHECK(hipMemcpy(host, b, b_bytes, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < b_bytes / sizeof(uint32_t); ++i) {
                const bool written = copy_b || (i * sizeof(uint32_t)) % 128 == 0;
                if (host[i] != (written ? 2u : 1u)) fail("incorrect control buffer");
            }
        }
    }
    char params[384];
    std::snprintf(params, sizeof(params), "\"array_bytes\":%llu,\"num_dwords\":%llu,\"stride_bytes\":128,"
                  "\"condition\":\"%s\",\"vector_add_warmup\":%s,\"verification\":\"%s\"",
                  static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(accesses),
                  condition.c_str(), bench_vector_add_warmup() ? "true" : "false",
                  bench_verification_label("scan_checksums_v1"));
    bench_emit_iter("sequential_scan_read", 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
    if (twos) BENCH_TIMING_CHECK(hipHostFree(twos));
    if (use_b) BENCH_TIMING_CHECK(hipFree(b));
    BENCH_TIMING_CHECK(hipHostFree(host));
    BENCH_TIMING_CHECK(hipFree(result));
    BENCH_TIMING_CHECK(hipFree(a));
    BENCH_TIMING_CHECK(hipModuleUnload(writer));
    BENCH_TIMING_CHECK(hipModuleUnload(reader));
}
