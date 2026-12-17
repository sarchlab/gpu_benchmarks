/**
 * wide_memory.cu — warp loads and stores of 1 to 16 dwords per lane, issued as
 * 32-, 64- and 128-bit instructions. See README.md.
 */

#include "../../../common_cuda/micro.h"

/* D dwords at p with the widest instructions: 1, 2 or D/4 times 4 dwords. */
template <int D>
__device__ __forceinline__ uint32_t load_sum(const uint32_t *p)
{
    if (D == 1) return *p;
    if (D == 2) {
        const uint2 v = *(const uint2 *)p;
        return v.x + v.y;
    }
    uint4 v[D / 4 + 1];
#pragma unroll
    for (int i = 0; i < D / 4; ++i) v[i] = ((const uint4 *)p)[i];
    uint32_t sum = 0;
#pragma unroll
    for (int i = 0; i < D / 4; ++i) sum += micro_sum(v[i]);
    return sum;
}

template <int D>
__device__ __forceinline__ void read_body(const uint32_t *data, uint32_t *out,
                                          uint32_t stride_words, uint32_t rounds, uint32_t zero)
{
    const uint32_t *p = data + (threadIdx.x % WARP) * stride_words;
    uint32_t sum = 0;
    for (uint32_t r = 0; r < rounds; ++r) {
        const uint32_t v = load_sum<D>(p);
        sum += v;
        p += v & zero;
    }
    out[threadIdx.x] = sum;
}

template <int D>
__device__ __forceinline__ void write_body(uint32_t *data, uint32_t stride_words, uint32_t rounds)
{
    const uint32_t lane = threadIdx.x % WARP, v = lane << 16;
    uint32_t *p = data + lane * stride_words;
    for (uint32_t r = 0; r < rounds; ++r) {
        if (D == 1) micro_store(p, v);
        if (D == 2) micro_store2(p, v, v + 1);
#pragma unroll
        for (int i = 0; i + 4 <= D; i += 4) micro_store4(p + i, v + i, v + i + 1, v + i + 2, v + i + 3);
    }
}

__global__ void wide_read(const uint32_t *data, uint32_t *out, uint32_t stride_words,
                          uint32_t rounds, uint32_t dwords, uint32_t zero)
{
    switch (dwords) {
    case 1: read_body<1>(data, out, stride_words, rounds, zero); break;
    case 2: read_body<2>(data, out, stride_words, rounds, zero); break;
    case 4: read_body<4>(data, out, stride_words, rounds, zero); break;
    case 8: read_body<8>(data, out, stride_words, rounds, zero); break;
    case 12: read_body<12>(data, out, stride_words, rounds, zero); break;
    case 16: read_body<16>(data, out, stride_words, rounds, zero); break;
    }
}

__global__ void wide_write(uint32_t *data, uint32_t stride_words, uint32_t rounds, uint32_t dwords)
{
    switch (dwords) {
    case 1: write_body<1>(data, stride_words, rounds); break;
    case 2: write_body<2>(data, stride_words, rounds); break;
    case 4: write_body<4>(data, stride_words, rounds); break;
    case 8: write_body<8>(data, stride_words, rounds); break;
    case 12: write_body<12>(data, stride_words, rounds); break;
    case 16: write_body<16>(data, stride_words, rounds); break;
    }
}

int main()
{
    const uint32_t dwords = std::stoul(micro_choice("dwords_per_lane", "1", {"1", "2", "4", "8", "12", "16"}));
    const uint32_t rounds = micro_uint("rounds", 512, 1, 1u << 20);
    const uint32_t waves = micro_uint("num_waves", 1, 1, 32);
    const uint32_t stride = std::stoul(micro_choice("lane_stride_bytes", "0", {"0", "64", "128"}));
    const bool read = micro_choice("operation", "read", {"read", "write"}) == "read";

    const uint32_t stride_words = stride ? stride / 4 : dwords, threads = waves * WARP;
    const size_t words = (size_t)(WARP - 1) * stride_words + dwords;
    std::vector<uint32_t> data = read ? micro_pattern(words) : std::vector<uint32_t>(words, 0xffffffffu);
    std::vector<uint32_t> sums(threads, 0);
    uint32_t *d_data = micro_upload(data), *d_out = micro_upload(sums);

    char params[256];
    snprintf(params, sizeof(params),
             "\"dwords_per_lane\":%u,\"rounds\":%u,\"num_waves\":%u,\"lane_stride_bytes\":%u,"
             "\"operation\":\"%s\"",
             dwords, rounds, waves, stride, read ? "read" : "write");
    const double gpu_ms = bench_run_once(read ? "wide_read" : "wide_write", params, [&]() {
        if (read)
            wide_read<<<1, threads>>>(d_data, d_out, stride_words, rounds, dwords, 0);
        else
            wide_write<<<1, threads>>>(d_data, stride_words, rounds, dwords);
    });

    if (read) {
        for (uint32_t i = 0; i < threads; ++i)
            for (uint32_t j = 0; j < dwords; ++j)
                sums[i] += rounds * data[(i % WARP) * stride_words + j];
    } else {
        for (uint32_t lane = 0; lane < WARP; ++lane)
            for (uint32_t j = 0; j < dwords; ++j) data[lane * stride_words + j] = (lane << 16) + j;
    }
    micro_expect("sums", d_out, sums);
    micro_expect("data", d_data, data);
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
