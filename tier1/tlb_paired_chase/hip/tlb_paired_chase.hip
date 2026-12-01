#include "paired_chain.h"
#include "../../../common_hip/vector_pointer_chase.h"

// Materialize only the two dwords per pair. Initialization has a distinct
// kernel name so rocprof can filter it out of the chase counters.
__global__ void link_pairs(uint32_t *chain, const uint32_t *order, uint32_t count)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) chain[order[i] / sizeof(uint32_t)] = order[(i + 1) % count];
}

int main(int argc, char **argv)
{
    if (argc > 2) {
        fprintf(stderr, "Usage: tlb_paired_chase [num_pairs]\n");
        return EXIT_FAILURE;
    }
    uint32_t pairs = parameter("BENCH_PARAM_num_pairs", argc > 1 ? argv[1] : "32", UINT32_MAX);
    uint32_t boundary = parameter("BENCH_PARAM_boundary_bytes", "4096", UINT32_MAX);
    uint32_t laps = parameter("BENCH_PARAM_measure_laps", "128", UINT32_MAX);
    uint32_t seed = parameter("BENCH_PARAM_rng_seed", "42", UINT32_MAX);
    const char *layout = getenv("BENCH_PARAM_layout");
    if (!layout) layout = "within";
    if (strcmp(layout, "within") && strcmp(layout, "cross")) {
        fprintf(stderr, "layout must be within or cross\n");
        return EXIT_FAILURE;
    }
    if (!paired_chase::valid_geometry(pairs, boundary, laps)) {
        fprintf(stderr, "Require positive pairs/laps, power-of-two boundary >= 4096, "
                        "span <= 4 GiB, and 2 * pairs * laps + 1 <= UINT32_MAX\n");
        return EXIT_FAILURE;
    }
    require_gfx942("tlb_paired_chase");
    auto order = paired_chase::make_order(pairs, boundary, !strcmp(layout, "cross"), seed);
    const uint32_t count = order.size();
    const uint32_t accesses = laps * count + 1;
    const size_t alignment = 2ull * boundary;
    const size_t span = paired_chase::region_count(pairs) * alignment;
    uint8_t *allocation;
    uint32_t *d_order, *d_result;
    BENCH_TIMING_CHECK(hipMalloc(&allocation, span + alignment - 1));
    const auto padding = paired_chase::alignment_padding(reinterpret_cast<uintptr_t>(allocation), alignment);
    auto *chain = reinterpret_cast<uint32_t *>(allocation + padding);
    fprintf(stderr, "Aligned virtual base %p, span %zu bytes\n", static_cast<void *>(chain), span);
    BENCH_TIMING_CHECK(hipMalloc(&d_order, count * sizeof(uint32_t)));
    BENCH_TIMING_CHECK(hipMalloc(&d_result, sizeof(uint32_t)));
    BENCH_TIMING_CHECK(hipMemcpy(d_order, order.data(), count * sizeof(uint32_t), hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemset(d_result, 0xff, sizeof(uint32_t)));
    link_pairs<<<(count + 255) / 256, 256>>>(chain, d_order, count);
    BENCH_TIMING_CHECK(hipGetLastError());
    BENCH_TIMING_CHECK(hipDeviceSynchronize());

    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    bench_lap_t lap = bench_time_op(&timer, [&]() {
        vector_pointer_chase_kernel<<<1, 1>>>(chain, order.front(), accesses, d_result);
    });
    bench_timer_destroy(&timer);

    uint32_t observed;
    BENCH_TIMING_CHECK(hipMemcpy(&observed, d_result, sizeof(observed), hipMemcpyDeviceToHost));
    BENCH_TIMING_CHECK(hipFree(d_result));
    BENCH_TIMING_CHECK(hipFree(d_order));
    BENCH_TIMING_CHECK(hipFree(allocation));
    if (observed != order[1]) {
        fprintf(stderr, "Terminal byte offset %u, expected %u\n", observed, order[1]);
        return EXIT_FAILURE;
    }
    char params[384];
    snprintf(params, sizeof(params),
             "\"num_pairs\":%u,\"boundary_bytes\":%u,\"layout\":\"%s\",\"measure_laps\":%u,"
             "\"rng_seed\":%u,\"num_accesses\":%u,\"region_span_bytes\":%zu,"
             "\"pair_distance_bytes\":%u,\"active_lanes\":1,\"vector_add_warmup\":%s",
             pairs, boundary, layout, laps, seed, accesses, span, paired_chase::distance,
             bench_vector_add_warmup() ? "true" : "false");
    bench_emit_iter("vector_pointer_chase_kernel", 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
