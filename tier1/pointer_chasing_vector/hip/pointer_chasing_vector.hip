#include "../../../common_hip/cdna_arch.h"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "../../../common_hip/bench_timing.h"

// Each active lane carries the same byte offset from one load to the next.
extern "C" __global__ void vector_pointer_chase_kernel(
    const uint32_t *chain, uint32_t offset, uint32_t accesses, uint32_t *result)
{
#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__gfx942__) && !defined(__gfx950__)
#error "vector_pointer_chase_kernel requires gfx942 or gfx950"
#endif
    asm volatile(
        "1:\n\t"
        "global_load_dword %0, %0, %2\n\t"
        "s_waitcnt vmcnt(0)\n\t"
        "s_sub_u32 %1, %1, 1\n\t"
        "s_cmp_lg_u32 %1, 0\n\t"
        "s_cbranch_scc1 1b"
        : "+&v"(offset), "+&s"(accesses) : "s"(chain) : "scc", "memory");
    result[threadIdx.x] = offset;
#endif
}

static uint64_t parameter(const char *name, const char *fallback, uint64_t max)
{
    const char *str = getenv(name);
    if (!str) str = fallback;
    char *end;
    errno = 0;
    unsigned long long value = strtoull(str, &end, 10);
    if (!*str || strspn(str, "0123456789") != strlen(str) || *end ||
        errno || value > max) {
        fprintf(stderr, "Invalid %s: %s\n", name, str);
        exit(EXIT_FAILURE);
    }
    return value;
}

int main(int argc, char **argv)
{
    const size_t bytes = parameter("BENCH_PARAM_array_bytes", argc > 1 ? argv[1] : "2097152",
                                   1ULL << 32);
    const uint32_t spacing = parameter("BENCH_PARAM_cacheline_bytes", "64", UINT32_MAX);
    const uint32_t laps = parameter("BENCH_PARAM_measure_laps", "4", UINT32_MAX);
    const uint32_t seed = parameter("BENCH_PARAM_rng_seed", "42", UINT32_MAX);
    const uint32_t active_lanes = parameter("BENCH_PARAM_active_lanes", "1", UINT32_MAX);
    if (active_lanes != 1 && active_lanes != 64) {
        fprintf(stderr, "active_lanes must be 1 or 64\n");
        return EXIT_FAILURE;
    }
    if (!laps || !spacing || spacing % 4 || bytes % 4 || bytes / spacing < 2) {
        fprintf(stderr, "Require word-aligned sizes, at least two nodes and positive measure_laps\n");
        return EXIT_FAILURE;
    }
    if (argc > 2) {
        fprintf(stderr, "Usage: pointer_chasing_vector [array_bytes]\n");
        return EXIT_FAILURE;
    }

    const uint32_t nodes = bytes / spacing;
    // Choose a non-whole-lap endpoint even when the floor or ceiling applies.
    uint64_t requested = static_cast<uint64_t>(laps) * nodes;
    uint32_t accesses = std::min<uint64_t>(16000000, std::max<uint64_t>(131072, requested));
    if (accesses % nodes == 0) ++accesses;
    if (getenv("BENCH_PARAM_num_accesses")) {
        accesses = parameter("BENCH_PARAM_num_accesses", "", UINT32_MAX);
        if (!accesses) {
            fprintf(stderr, "num_accesses must be positive\n");
            return EXIT_FAILURE;
        }
    }

    int device;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, device));
    if (strcspn(prop.gcnArchName, ":") != strlen("gfx942") ||
        !bench_cdna_arch(prop.gcnArchName)) {
        fprintf(stderr, "pointer_chasing_vector requires gfx942 or gfx950, found %s\n", prop.gcnArchName);
        return EXIT_FAILURE;
    }

    std::vector<uint32_t> chain(bytes / 4);
    std::vector<uint32_t> order(nodes);
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    for (uint32_t i = 0; i < nodes; ++i)
        chain[(order[i] * spacing) / 4] = order[(i + 1) % nodes] * spacing;
    const uint32_t start = order.front() * spacing;
    const uint32_t expected = order[accesses % nodes] * spacing;
    const uint32_t primer = std::min(nodes, std::max(1u, (256u << 20) / spacing));

    std::vector<uint32_t> results(2 * active_lanes);
    const size_t result_bytes = results.size() * sizeof(uint32_t);
    uint32_t *d_chain, *d_results;
    BENCH_TIMING_CHECK(hipMalloc(&d_chain, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&d_results, result_bytes));
    BENCH_TIMING_CHECK(hipMemcpy(d_chain, chain.data(), bytes, hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemset(d_results, 0xff, result_bytes));

    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    vector_pointer_chase_kernel<<<1, active_lanes>>>(d_chain, start, primer, d_results);
    BENCH_TIMING_CHECK(hipDeviceSynchronize());
    bench_lap_t lap = bench_time_op(&timer, [&]() {
        vector_pointer_chase_kernel<<<1, active_lanes>>>(d_chain, start, accesses, d_results + active_lanes);
    });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        BENCH_TIMING_CHECK(hipMemcpy(results.data(), d_results, result_bytes, hipMemcpyDeviceToHost));
    }
    BENCH_TIMING_CHECK(hipFree(d_results));
    BENCH_TIMING_CHECK(hipFree(d_chain));
    if (bench_cpu_verify()) {
        const uint32_t expected_primer = order[primer % nodes] * spacing;
        for (uint32_t lane = 0; lane < active_lanes; ++lane) {
            if (results[lane] != expected_primer || results[active_lanes + lane] != expected) {
                fprintf(stderr, "Lane %u terminal byte offsets: primer %u (expected %u), timed %u (expected %u)\n",
                        lane, results[lane], expected_primer, results[active_lanes + lane], expected);
                return EXIT_FAILURE;
            }
        }
    }

    char params[384];
    snprintf(params, sizeof(params),
             "\"array_bytes\":%zu,\"cacheline_bytes\":%u,\"num_accesses\":%u,"
             "\"active_lanes\":%u,\"measure_laps\":%u,\"rng_seed\":%u,\"warmup_accesses\":%u,\"cache_entry\":\"primed\","
             "\"vector_add_warmup\":%s,\"primer_launches\":1,\"verification\":\"%s\"",
             bytes, spacing, accesses, active_lanes, laps, seed, primer, bench_vector_add_warmup() ? "true" : "false", bench_verification_label("terminal_offsets_v1"));
    bench_emit_iter("vector_pointer_chase_kernel", 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
