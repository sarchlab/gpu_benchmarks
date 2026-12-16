/**
 * sustained_memory.cu — one block streams packed 16-byte accesses over a small
 * ring, waiting for the data after every `burst` loads. See README.md.
 */

#include "../../../common_cuda/micro.h"

static const uint32_t SLAB_WORDS = 128;     /* one instruction: 32 lanes x 16 bytes */
static const uint32_t RING_SLABS = 32;

template <int B>
__device__ __forceinline__ uint32_t read_ring(const uint32_t *ring, uint32_t mask, uint32_t count,
                                              uint32_t zero)
{
    const uint32_t *p = ring + (threadIdx.x % WARP) * 4;
    uint32_t sum = 0;
    for (uint32_t n = 0; n < count; n += B) {
        uint4 v[B];
#pragma unroll
        for (int b = 0; b < B; ++b) v[b] = *(const uint4 *)(p + ((n + b) & mask) * SLAB_WORDS);
        uint32_t got = 0;
#pragma unroll
        for (int b = 0; b < B; ++b) got += micro_sum(v[b]);
        sum += got;
        p += got & zero;
    }
    return sum;
}

__global__ void sustained_read(const uint32_t *data, uint32_t *out, uint32_t pitch_words,
                               uint32_t mask, uint32_t count, uint32_t burst, uint32_t zero)
{
    const uint32_t *ring = data + (threadIdx.x / WARP) * pitch_words;
    uint32_t sum = 0;
    switch (burst) {
    case 1: sum = read_ring<1>(ring, mask, count, zero); break;
    case 2: sum = read_ring<2>(ring, mask, count, zero); break;
    case 4: sum = read_ring<4>(ring, mask, count, zero); break;
    case 8: sum = read_ring<8>(ring, mask, count, zero); break;
    case 16: sum = read_ring<16>(ring, mask, count, zero); break;
    case 32: sum = read_ring<32>(ring, mask, count, zero); break;
    }
    out[threadIdx.x] = sum;
}

__global__ void sustained_write(uint32_t *data, uint32_t pitch_words, uint32_t mask, uint32_t count)
{
    const uint32_t v = threadIdx.x << 8;
    uint32_t *p = data + (threadIdx.x / WARP) * pitch_words + (threadIdx.x % WARP) * 4;
    for (uint32_t n = 0; n < count; ++n)
        micro_store4(p + (n & mask) * SLAB_WORDS, v, v + 1, v + 2, v + 3);
}

int main()
{
    const uint32_t burst = std::stoul(micro_choice("burst", "1", {"1", "2", "4", "8", "16", "32"}));
    const uint32_t count = micro_uint("instructions_per_lane", 512, 32, 1u << 20);
    const uint32_t waves = std::stoul(micro_choice("num_waves", "1", {"1", "2", "4", "8", "16", "32"}));
    const bool per_wave = micro_choice("footprint", "per_wave", {"per_wave", "per_group"}) == "per_wave";
    const bool read = micro_choice("operation", "read", {"read", "write"}) == "read";
    if (count % RING_SLABS) micro_fail("instructions_per_lane must be a multiple of 32");

    const uint32_t slabs = per_wave ? RING_SLABS : RING_SLABS / waves;
    const uint32_t pitch = slabs * SLAB_WORDS, threads = waves * WARP;
    std::vector<uint32_t> data = micro_pattern((size_t)waves * pitch), sums(threads, 0);
    uint32_t *d_data = micro_upload(data), *d_out = micro_upload(sums);

    char params[256];
    snprintf(params, sizeof(params),
             "\"burst\":%u,\"instructions_per_lane\":%u,\"num_waves\":%u,\"footprint\":\"%s\","
             "\"operation\":\"%s\"",
             burst, count, waves, per_wave ? "per_wave" : "per_group", read ? "read" : "write");
    const double gpu_ms = bench_run_once(read ? "sustained_read" : "sustained_write", params, [&]() {
        if (read)
            sustained_read<<<1, threads>>>(d_data, d_out, pitch, slabs - 1, count, burst, 0);
        else
            sustained_write<<<1, threads>>>(d_data, pitch, slabs - 1, count);
    });

    for (uint32_t i = 0; i < threads; ++i) {
        for (uint32_t s = 0; s < slabs; ++s) {
            for (uint32_t j = 0; j < 4; ++j) {
                uint32_t &word = data[(size_t)(i / WARP) * pitch + s * SLAB_WORDS + (i % WARP) * 4 + j];
                if (read) sums[i] += count / slabs * word;
                else word = (i << 8) + j;
            }
        }
    }
    micro_expect("sums", d_out, sums);
    micro_expect("data", d_data, data);
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
