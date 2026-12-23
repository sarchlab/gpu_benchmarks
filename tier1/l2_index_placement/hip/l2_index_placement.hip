#include "../../../common_hip/bench_timing.h"
#include "placement.h"

#include <chrono>
#include <numeric>
#include <random>

extern "C" const unsigned char _binary_l2_index_probe_hsaco_start[];
extern "C" const unsigned char _binary_l2_index_scout_hsaco_start[];

namespace {
namespace p = placement;
#define CHECK BENCH_TIMING_CHECK
[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "l2_index_placement: %s\n", reason);
    std::printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", reason);
    std::exit(EXIT_FAILURE);
}

std::string param(const char *key, const char *fallback) {
    const char *value = std::getenv(key);
    return value ? value : fallback;
}

uint32_t count() {
    const auto arg = param("BENCH_PARAM_base_count", "56");
    for (auto n : p::counts)
        if (arg == std::to_string(n)) return n;
    fail("unsupported base_count");
}

long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A single allocation stays live throughout scouting and the target run.
class Windows {
    hipMemGenericAllocationHandle_t handle;
    hipMemAccessDesc access{};
    void *reserved = nullptr;
    void *mapping = nullptr;

    void markers(hipMemcpyKind direction) {
        for (size_t i = 0; i < p::backing / p::page; ++i) {
            auto address = static_cast<char *>(mapping) + i * p::page;
            uint32_t expected = 0x1c400000u + i, actual = 0;
            if (direction == hipMemcpyHostToDevice) {
                CHECK(hipMemcpy(address, &expected, sizeof(expected), direction));
            } else {
                CHECK(hipMemcpy(&actual, address, sizeof(actual), direction));
                if (actual != expected) fail("backing marker mismatch");
            }
        }
    }

public:
    explicit Windows(int device) {
        int supported = 0;
        CHECK(hipDeviceGetAttribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, device));
        if (!supported) fail("requires HIP virtual memory management");
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = device;
        access.location = prop.location;
        access.flags = hipMemAccessFlagsProtReadWrite;
        size_t granularity;
        CHECK(hipMemGetAllocationGranularity(&granularity, &prop, hipMemAllocationGranularityMinimum));
        if (!granularity || p::page % granularity) fail("unsupported mapping granularity");
        CHECK(hipMemCreate(&handle, p::backing, &prop, 0));
        CHECK(hipMemAddressReserve(&reserved, p::reserve, 0, nullptr, 0));
    }

    uint32_t *bind(size_t slot) {
        uintptr_t va = p::target(reinterpret_cast<uintptr_t>(reserved));
        auto next = reinterpret_cast<void *>(va - slot * p::page);
        if (next != mapping) {
            bool remap = mapping != nullptr;
            if (remap) {
                CHECK(hipDeviceSynchronize());
                markers(hipMemcpyHostToDevice);
                CHECK(hipMemUnmap(mapping, p::backing));
            }
            mapping = next;
            CHECK(hipMemMap(mapping, p::backing, 0, handle, 0));
            CHECK(hipMemSetAccess(mapping, p::backing, &access, 1));
            if (remap) markers(hipMemcpyDeviceToHost);
        }
        return reinterpret_cast<uint32_t *>(va);
    }

    ~Windows() {
        if (mapping) CHECK(hipMemUnmap(mapping, p::backing));
        CHECK(hipMemRelease(handle));
        CHECK(hipMemAddressFree(reserved, p::reserve));
    }
};

struct Run {
    Windows windows;
    bool warm;
    std::string layout;
    hipModule_t main_module, scout_module;
    hipFunction_t probe_kernel, scout_kernel;
    uint32_t *host, *result;
    bench_timer_t timer;

    Run(int device, const std::string &name, bool warmup) : windows(device), warm(warmup), layout(name) {
        CHECK(hipModuleLoadData(&main_module, _binary_l2_index_probe_hsaco_start));
        CHECK(hipModuleLoadData(&scout_module, _binary_l2_index_scout_hsaco_start));
        CHECK(hipModuleGetFunction(&probe_kernel, main_module, "l2_index_probe"));
        CHECK(hipModuleGetFunction(&scout_kernel, scout_module, "l2_index_scout"));
        CHECK(hipMalloc(&result, 2 * sizeof(uint32_t)));
        CHECK(hipHostMalloc(&host, p::window, hipHostMallocDefault));
        std::fill_n(host, p::window / sizeof(uint32_t), 0u);
        bench_timer_create(&timer);
    }

    ~Run() {
        bench_timer_destroy(&timer);
        CHECK(hipHostFree(host));
        CHECK(hipFree(result));
        CHECK(hipModuleUnload(scout_module));
        CHECK(hipModuleUnload(main_module));
    }

    void prepare(uint32_t *data, const std::vector<uint32_t> &ring, bool full_warmup) {
        for (size_t i = 0; i < ring.size(); ++i)
            host[ring[i] / 4] = ring[(i + 1) % ring.size()];
        uint32_t sentinel[] = {UINT32_MAX, UINT32_MAX};
        CHECK(hipMemcpy(result, sentinel, sizeof(sentinel), hipMemcpyHostToDevice));
        if (warm && full_warmup) {
            bench_warmer_run();
        } else if (warm) {
            // Only scouts use this short eviction pass between candidate trials.
            bench_warmer_init();
            bench_warmer_kernel<<<4096, 256>>>(bench_warmer_buf, bench_warmer_n, 2);
            CHECK(hipGetLastError());
            CHECK(hipDeviceSynchronize());
        }
        for (size_t offset = 0; offset < p::window; offset += p::page)
            CHECK(hipMemcpy(data + offset / 4, host + offset / 4, p::page, hipMemcpyHostToDevice));
        for (auto offset : ring) host[offset / 4] = 0;
    }

    void launch(hipFunction_t kernel, uint32_t *data, uint32_t steps, uint32_t start) {
        void *args[] = {&data, &result, &steps, &start};
        CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr));
    }

    void verify(const std::vector<uint32_t> &ring, uint32_t steps) {
        uint32_t out[2], sum = 0;
        CHECK(hipMemcpy(out, result, sizeof(out), hipMemcpyDeviceToHost));
        for (uint32_t i = 1; i <= steps; ++i) sum += ring[i % ring.size()];
        if (out[0] != ring[steps % ring.size()] || out[1] != sum)
            fail("incorrect final offset or checksum");
    }

    p::Choice scout(std::mt19937 &random) {
        auto ring = probe::offsets(128, "xor", layout);
        std::array<size_t, p::slots> order;
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), random);
        p::Scores scores;
        unsigned trial = 0;
        for (auto slot : order) {
            auto data = windows.bind(slot);
            for (auto &score : scores[slot]) {
                prepare(data, ring, trial++ % p::slots == 0);
                auto begin = now_ns();
                launch(scout_kernel, data, p::scout_steps, ring.front());
                CHECK(hipDeviceSynchronize());
                auto duration = now_ns() - begin;
                verify(ring, p::scout_steps);
                score = duration * 1.68 / p::scout_steps;
                std::fprintf(stderr, "scout slot=%zu ns=%lld\n", slot, duration);
            }
        }
        auto choice = p::choose(scores);
        std::fprintf(stderr, "choice fast=%zu slow=%zu gap=%.6f at_ns=%lld\n",
                     choice.fast, choice.slow, choice.gap, now_ns());
        std::fflush(stderr);
        if (!choice.separated())
            std::puts("{\"type\":\"error\",\"severity\":\"warning\",\"message\":\"scout gap below 45 reference cycles per load\"}");
        return choice;
    }

    double measure(const p::Choice &choice, uint32_t bases, bool slow) {
        size_t slot = slow ? choice.slow : choice.fast;
        auto data = windows.bind(slot);
        auto ring = probe::offsets(bases, "xor", layout);
        prepare(data, ring, true);
        auto lap = bench_time_op(&timer, [&] {
            launch(probe_kernel, data, p::steps, ring.front());
        });
        if (bench_cpu_verify()) verify(ring, p::steps);
        char params[512];
        std::snprintf(params, sizeof(params),
                      "\"base_count\":%u,\"pattern\":\"xor\",\"layout\":\"%s\",\"placement\":\"%s\","
                      "\"steps\":%u,\"slot\":%zu,\"va\":\"%p\",\"scout_gap\":%.6f,"
                      "\"scout_separated\":%s,\"vector_add_warmup\":%s,\"verification\":\"%s\"",
                      bases, layout.c_str(), slow ? "slow" : "fast", p::steps, slot,
                      static_cast<void *>(data), choice.gap, choice.separated() ? "true" : "false",
                      warm ? "true" : "false", bench_verification_label("offset_and_sum_v1"));
        bench_emit_iter("l2_index_probe", 0, &lap, params);
        return lap.gpu_ms;
    }
};
}  // namespace

int main(int argc, char **argv) {
    bool sweep = argc == 3 && !std::strcmp(argv[1], "--sweep");
    if (argc != 1 && !sweep) fail("usage: l2_index_placement [--sweep SEED]");
    unsigned seed = 0;
    if (sweep) {
        seed = std::strtoul(argv[2], nullptr, 10);
        if (std::to_string(seed) != argv[2]) fail("invalid sweep seed");
        if (std::getenv("BENCH_PARAM_base_count") || std::getenv("BENCH_PARAM_placement"))
            fail("sweep chooses all base counts and placements");
    }
    auto bases = count();
    auto layout = param("BENCH_PARAM_layout", "tile");
    auto mode = param("BENCH_PARAM_placement", "fast");
    if (layout != "tile" && layout != "tile_shifted") fail("unsupported layout");
    if (mode != "fast" && mode != "slow") fail("unsupported placement");
    if (param("BENCH_PARAM_pattern", "xor") != "xor") fail("unsupported pattern");
    auto warm = param("BENCH_PARAM_vector_add_warmup", sweep ? "false" : "true");
    if (warm != "true" && warm != "false") fail("invalid vector_add_warmup");

    int device;
    hipDeviceProp_t prop;
    CHECK(hipGetDevice(&device));
    CHECK(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx942", 6) ||
        (prop.gcnArchName[6] && prop.gcnArchName[6] != ':')) fail("requires gfx942");

    Run run(device, layout, warm == "true");
    std::mt19937 random(seed);
    auto choice = run.scout(random);
    double total = 0;
    if (sweep) {
        std::vector<uint32_t> order(std::begin(p::counts), std::end(p::counts));
        std::shuffle(order.begin(), order.end(), random);
        for (auto n : order) {
            bool slow_first = random() & 1u;
            total += run.measure(choice, n, slow_first);
            total += run.measure(choice, n, !slow_first);
        }
    } else {
        total = run.measure(choice, bases, mode == "slow");
    }
    bench_emit_summary(total);
}
