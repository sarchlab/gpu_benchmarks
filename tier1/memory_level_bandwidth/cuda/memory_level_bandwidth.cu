/**
 * memory_level_bandwidth.cu — streams packed 16-byte accesses over a working
 * set that is split evenly across the warps of many blocks. See README.md.
 */

#include "../../../common_cuda/micro.h"

static const uint32_t WARPS_PER_BLOCK = 8;
static const uint32_t SLAB_WORDS = 128;     /* one instruction: 32 lanes x 16 bytes */

/* The slabs [start, start + count) of warp g: the first `rest` warps get one more. */
#define SLAB_COUNT(g) (per_warp + ((g) < rest ? 1 : 0))
#define SLAB_START(g) ((g) * per_warp + ((g) < rest ? (g) : rest))

template <int B>
__device__ __forceinline__ uint32_t read_range(const uint32_t *first, uint32_t count,
                                               uint32_t sweeps)
{
    const uint32_t total = count * sweeps;
    uint32_t sum = 0, at = 0, n = 0;
    for (; n + B <= total; n += B) {
        uint4 v[B];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            v[b] = *(const uint4 *)(first + (size_t)at * SLAB_WORDS);
            if (++at == count) at = 0;
        }
#pragma unroll
        for (int b = 0; b < B; ++b) sum += micro_sum(v[b]);
    }
    for (; n < total; ++n) {
        sum += micro_sum(*(const uint4 *)(first + (size_t)at * SLAB_WORDS));
        if (++at == count) at = 0;
    }
    return sum;
}

__global__ void memory_level_bandwidth_read(const uint32_t *data, uint32_t *out, uint32_t per_warp,
                                            uint32_t rest, uint32_t sweeps, uint32_t burst)
{
    const uint32_t g = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const uint32_t *first = data + (size_t)SLAB_START(g) * SLAB_WORDS + lane * 4;
    const uint32_t count = SLAB_COUNT(g);
    out[g * WARP + lane] = burst == 32 ? read_range<32>(first, count, sweeps)
                                       : read_range<8>(first, count, sweeps);
}

__global__ void memory_level_bandwidth_write(uint32_t *data, uint32_t per_warp, uint32_t rest,
                                             uint32_t sweeps)
{
    const uint32_t g = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP, lane = threadIdx.x % WARP;
    uint32_t *first = data + (size_t)SLAB_START(g) * SLAB_WORDS + lane * 4;
    const uint32_t total = SLAB_COUNT(g) * sweeps, v = lane << 8;
    uint32_t at = 0;
    for (uint32_t n = 0; n < total; ++n) {
        micro_store4(first + (size_t)at * SLAB_WORDS, v, v + 1, v + 2, v + 3);
        if (++at == SLAB_COUNT(g)) at = 0;
    }
}

int main()
{
    const uint32_t mib = micro_uint("working_set_mib", 24, 1, 512);
    const uint32_t blocks = micro_uint("workgroups", 114, 1, 256);
    const uint32_t passes = micro_uint("passes", 1, 1, 4);
    const uint32_t burst = std::stoul(micro_choice("burst", "8", {"8", "32"}));
    const bool read = micro_choice("operation", "read", {"read", "write"}) == "read";

    const uint32_t sweeps = passes * ((128 + mib - 1) / mib);   /* a pass moves at least 128 MiB */
    const uint32_t warps = blocks * WARPS_PER_BLOCK, slabs = mib * 2048;
    const uint32_t per_warp = slabs / warps, rest = slabs % warps;
    std::vector<uint32_t> data = micro_pattern((size_t)slabs * SLAB_WORDS);
    std::vector<uint32_t> sums((size_t)warps * WARP, 0);
    uint32_t *d_data = micro_upload(data), *d_out = micro_upload(sums);

    const char *name = read ? "memory_level_bandwidth_read" : "memory_level_bandwidth_write";
    char params[320];
    snprintf(params, sizeof(params),
             "\"working_set_mib\":%u,\"workgroups\":%u,\"passes\":%u,\"burst\":%u,\"operation\":\"%s\","
             "\"sweeps\":%u,\"payload_bytes_moved\":%llu",
             mib, blocks, passes, burst, read ? "read" : "write", sweeps,
             (unsigned long long)sweeps * slabs * SLAB_WORDS * 4);
    const double gpu_ms = bench_run_once(name, params, [&]() {
        if (read)
            memory_level_bandwidth_read<<<blocks, WARPS_PER_BLOCK * WARP>>>(
                d_data, d_out, per_warp, rest, sweeps, burst);
        else
            memory_level_bandwidth_write<<<blocks, WARPS_PER_BLOCK * WARP>>>(
                d_data, per_warp, rest, sweeps);
    });

    for (uint32_t g = 0; g < warps; ++g) {
        for (uint32_t s = SLAB_START(g); s < SLAB_START(g) + SLAB_COUNT(g); ++s) {
            for (uint32_t i = 0; i < SLAB_WORDS; ++i) {
                uint32_t &word = data[(size_t)s * SLAB_WORDS + i];
                if (read) sums[g * WARP + i / 4] += sweeps * word;
                else word = ((i / 4) << 8) + i % 4;
            }
        }
    }
    micro_expect("sums", d_out, sums);
    micro_expect("data", d_data, data);
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
