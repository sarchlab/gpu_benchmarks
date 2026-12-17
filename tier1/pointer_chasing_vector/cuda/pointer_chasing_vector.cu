/**
 * pointer_chasing_vector.cu — one warp with 1 to 32 active lanes follows a
 * shuffled cycle of nodes; every lane carries the same byte offset, so each
 * step is one coalesced load. An untimed primer walks the cycle first. See
 * README.md.
 */

#include <algorithm>
#include <numeric>
#include <random>

#include "../../../common_cuda/micro.h"

static const uint32_t PRIMER_CAP_BYTES = 48u << 20;   /* larger chains are not primed */
static const uint32_t TIMED_ACCESSES = 131072;

__device__ __forceinline__ void chase(const uint32_t *chain, uint32_t offset, uint32_t accesses,
                                      uint32_t *out)
{
    for (uint32_t i = 0; i < accesses; ++i) offset = chain[offset / 4];
    out[threadIdx.x] = offset;
}

__global__ void vector_pointer_chase_kernel(const uint32_t *chain, uint32_t offset,
                                            uint32_t accesses, uint32_t *out)
{
    chase(chain, offset, accesses, out);
}

/* The same code under its own name, so that a trace replay can tell them apart. */
__global__ void vector_pointer_chase_primer(const uint32_t *chain, uint32_t offset,
                                            uint32_t accesses, uint32_t *out)
{
    chase(chain, offset, accesses, out);
}

int main()
{
    const uint32_t bytes = micro_uint("array_bytes", 2u << 20, 256, 1u << 31);
    const uint32_t lanes = micro_uint("active_lanes", 32, 1, WARP);
    const uint32_t spacing = micro_uint("cacheline_bytes", 64, 4, 4096);
    const uint32_t seed = micro_uint("rng_seed", 42, 0, 0xffffffffu);
    if (spacing % 4 || bytes % 4 || bytes / spacing < 2)
        micro_fail("array_bytes and cacheline_bytes must be multiples of 4 with at least 2 nodes");

    const uint32_t nodes = bytes / spacing;
    const uint32_t accesses = TIMED_ACCESSES + (TIMED_ACCESSES % nodes == 0 ? 1 : 0);
    const uint32_t primer = bytes <= PRIMER_CAP_BYTES ? nodes : 1;
    std::vector<uint32_t> chain(bytes / 4, 0), order(nodes);
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    for (uint32_t i = 0; i < nodes; ++i)
        chain[(size_t)order[i] * (spacing / 4)] = order[(i + 1) % nodes] * spacing;

    uint32_t *d_chain = micro_upload(chain);
    uint32_t *d_out = micro_upload(std::vector<uint32_t>(WARP, 0));
    const uint32_t start = order[0] * spacing;

    /* Warmer first, then the primer: nothing may evict the chain after it. */
    bench_pass_warm();
    vector_pointer_chase_primer<<<1, lanes>>>(d_chain, start, primer, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());

    bench_timer_t timer;
    bench_timer_create(&timer);
    const bench_lap_t lap = bench_time_op(&timer, [&]() {
        vector_pointer_chase_kernel<<<1, lanes>>>(d_chain, start, accesses, d_out);
    });
    bench_timer_destroy(&timer);

    std::vector<uint32_t> expected(WARP, 0);
    for (uint32_t i = 0; i < lanes; ++i) expected[i] = order[accesses % nodes] * spacing;
    micro_expect("offsets", d_out, expected);
    CUDA_CHECK(cudaFree(d_chain));

    char params[256];
    snprintf(params, sizeof(params),
             "\"array_bytes\":%u,\"active_lanes\":%u,\"cacheline_bytes\":%u,\"rng_seed\":%u,"
             "\"num_accesses\":%u,\"warmup_accesses\":%u",
             bytes, lanes, spacing, seed, accesses, primer);
    bench_emit_iter("vector_pointer_chase_kernel", 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
    return EXIT_SUCCESS;
}
