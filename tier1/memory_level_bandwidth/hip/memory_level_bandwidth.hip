// Streams a working set split across one workgroup per CU; see README.md.
#include "../../../common_hip/cdna_arch.h"
#include "../../../common_hip/bench_timing.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#define MLB_IMAGES(X)                                          \
    X(read, 8, default) X(read, 8, device_scope)               \
    X(read, 32, default) X(read, 32, device_scope)             \
    X(write, 8, default) X(write, 8, device_scope)             \
    X(write, 32, default) X(write, 32, device_scope)
#define MLB_DECLARE(op, k, policy) \
    extern const unsigned char _binary_memory_level_bandwidth_##op##_k##k##_##policy##_hsaco_start[];
extern "C" {
MLB_IMAGES(MLB_DECLARE)
}

constexpr uint32_t waves_per_group = 4;
constexpr uint32_t slab_bytes = 1024;
constexpr uint32_t slab_words = slab_bytes / 4;
constexpr uint32_t guard_words = 64;
constexpr uint32_t guard = 0xbaadf00d, untouched = 0xffffffff;

[[noreturn]] static void fail(const std::string &message)
{
    std::fprintf(stderr, "%s\n", message.c_str());
    std::printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", message.c_str());
    std::exit(EXIT_FAILURE);
}

static std::string setting(const char *name, const char *fallback,
                           std::initializer_list<const char *> allowed)
{
    const std::string key = std::string("BENCH_PARAM_") + name;
    const char *value = std::getenv(key.c_str());
    const std::string text = value ? value : fallback;
    for (const char *choice : allowed)
        if (text == choice) return text;
    fail("Unsupported value for " + key);
}

static uint32_t input_word(size_t i) { return 0x9e3779b9u ^ static_cast<uint32_t>(i); }
static uint32_t store_word(uint32_t lane, uint32_t j) { return (0x5a5a0000u ^ (lane << 2)) | j; }

// The image embedded for one operation, burst and cache policy.
static const unsigned char *code_object(const std::string &symbol)
{
#define MLB_MATCH(op, k, policy)                                            \
    if (symbol == "memory_level_bandwidth_" #op "_k" #k "_" #policy)        \
        return _binary_memory_level_bandwidth_##op##_k##k##_##policy##_hsaco_start;
    MLB_IMAGES(MLB_MATCH)
#undef MLB_MATCH
    fail("No code object for " + symbol);
}

int main()
{
    const std::string op = setting("operation", "read", {"read", "write"});
    const std::string policy = setting("cache_policy", "default", {"default", "device_scope"});
    const uint32_t groups = std::stoul(setting("workgroups", "8",
        {"1", "8", "32", "64", "96", "128", "160", "224", "256", "304"}));
    const uint32_t mib = std::stoul(setting("working_set_mib", "24",
        {"2", "4", "8", "16", "24", "32", "48", "64", "96", "128", "192", "256", "320", "384", "512"}));
    const uint32_t burst = std::stoul(setting("burst", "8", {"8", "32"}));
    const uint32_t passes = std::stoul(setting("passes", "1", {"1", "2", "4"}));
    const bool read = op == "read";
    // One pass is k sweeps of every wave's range, so each pass moves at least 128 MiB.
    const uint32_t k = (128 + mib - 1) / mib;
    uint32_t sweeps = passes * k;

    const uint32_t waves = groups * waves_per_group;
    const uint32_t slabs = mib * 1024;  // 1 KiB slabs in mib MiB
    uint32_t q = slabs / waves, r = slabs % waves;
    const size_t words = static_cast<size_t>(slabs) * slab_words;

    int device;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, device));
    if (!bench_cdna_arch(prop.gcnArchName))
        fail("memory_level_bandwidth requires gfx942 or gfx950");
    if (groups == 256 && std::strncmp(prop.gcnArchName, "gfx950", 6))
        fail("workgroups=256 is the gfx950 full-CU endpoint");
    if (static_cast<uint32_t>(prop.multiProcessorCount) < groups)
        fail("memory_level_bandwidth needs one CU per workgroup");

    const std::string symbol = "memory_level_bandwidth_" + op + "_k" + std::to_string(burst) + "_" + policy;
    const unsigned char *image = code_object(symbol);
    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, image));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, symbol.c_str()));

    // Guards follow both usable ranges.
    std::vector<uint32_t> data(words + guard_words, untouched);
    std::vector<uint32_t> sums(static_cast<size_t>(waves) * 64 + guard_words, untouched);
    if (read)
        for (size_t i = 0; i < words; ++i) data[i] = input_word(i);
    for (uint32_t i = 0; i < guard_words; ++i) data[words + i] = sums[waves * 64 + i] = guard;
    uint32_t *gpu_data, *gpu_sums;
    BENCH_TIMING_CHECK(hipMalloc(&gpu_data, data.size() * 4));
    BENCH_TIMING_CHECK(hipMalloc(&gpu_sums, sums.size() * 4));
    BENCH_TIMING_CHECK(hipMemcpy(gpu_data, data.data(), data.size() * 4, hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemcpy(gpu_sums, sums.data(), sums.size() * 4, hipMemcpyHostToDevice));

    uint32_t unused = 0;
    void *args[] = {&gpu_data, &gpu_sums, &q, &r, &sweeps, &unused};
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    const auto lap = bench_time_op(&timer, [&]() {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, groups, 1, 1, waves_per_group * 64, 1, 1,
                                                0, 0, args, nullptr));
    });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        std::vector<uint32_t> expected_data = data, expected_sums = sums;
        for (uint32_t g = 0; g < waves; ++g) {
            const uint32_t count = q + (g < r), start = g * q + std::min(g, r);
            const uint32_t n = sweeps * count;
            for (uint32_t lane = 0; lane < 64; ++lane) {
                if (!read) {
                    for (uint32_t s = 0; s < count; ++s)
                        for (uint32_t j = 0; j < 4; ++j)
                            expected_data[(start + s) * size_t(slab_words) + lane * 4 + j] = store_word(lane, j);
                    continue;
                }
                // Each slot register holds the last of its instructions k = slot (mod burst).
                uint32_t sum = 0;
                for (uint32_t slot = 0; slot < burst && slot < n; ++slot) {
                    const uint32_t k = slot + (n - 1 - slot) / burst * burst;
                    const size_t base = (start + k % count) * size_t(slab_words) + lane * 4;
                    for (uint32_t j = 0; j < 4; ++j) sum += data[base + j];
                }
                expected_sums[g * 64 + lane] = sum;
            }
        }
        for (const auto &check : {std::make_pair(gpu_data, &expected_data), std::make_pair(gpu_sums, &expected_sums)}) {
            std::vector<uint32_t> actual(check.second->size());
            BENCH_TIMING_CHECK(hipMemcpy(actual.data(), check.first, actual.size() * 4, hipMemcpyDeviceToHost));
            if (actual != *check.second)
                fail(check.first == gpu_data ? "Data or guard mismatch" : "Checksum or guard mismatch");
        }
    }
    BENCH_TIMING_CHECK(hipFree(gpu_sums));
    BENCH_TIMING_CHECK(hipFree(gpu_data));
    BENCH_TIMING_CHECK(hipModuleUnload(module));

    char params[512];
    std::snprintf(params, sizeof(params),
                  "\"operation\":\"%s\",\"cache_policy\":\"%s\",\"workgroups\":%u,\"working_set_mib\":%u,"
                  "\"burst\":%u,\"passes\":%u,\"sweeps_per_pass\":%u,\"sweeps\":%u,"
                  "\"threads_per_block\":%u,\"slabs_per_wave\":%u,"
                  "\"waves_with_extra_slab\":%u,\"payload_bytes_moved\":%llu,\"verification\":\"%s\"",
                  op.c_str(), policy.c_str(), groups, mib, burst, passes, k, sweeps, waves_per_group * 64, q, r,
                  static_cast<unsigned long long>(sweeps) * slabs * slab_bytes,
                  bench_verification_label("full_cpu_v1"));
    bench_emit_iter(symbol.c_str(), 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
