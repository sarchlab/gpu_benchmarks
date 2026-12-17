/**
 * strided_read.cu — repeated 4-byte warp loads whose lanes are a fixed number
 * of bytes apart. One load is outstanding per warp. See README.md.
 */

#include "../../../common_cuda/micro.h"

__global__ void strided_access(const uint32_t *data, uint32_t *out, uint32_t stride_words,
                               uint32_t pitch_words, uint32_t count, uint32_t zero)
{
    const uint32_t *p = data + (size_t)(threadIdx.x / WARP) * pitch_words +
                        (size_t)(threadIdx.x % WARP) * stride_words;
    uint32_t sum = 0;
    for (uint32_t r = 0; r < count; ++r) {
        const uint32_t v = *p;
        sum += v;
        p += v & zero;
    }
    out[threadIdx.x] = sum;
}

int main()
{
    const uint32_t stride = micro_uint("lane_stride_bytes", 4, 0, 1u << 20);
    const uint32_t count = micro_uint("reads_per_lane", 512, 1, 1u << 20);
    const uint32_t waves = micro_uint("num_waves", 1, 1, 32);
    const bool private_waves = micro_choice("wave_layout", "shared", {"shared", "private"}) == "private";
    if (stride % 4) micro_fail("lane_stride_bytes must be a multiple of 4");

    const uint32_t stride_words = stride / 4, threads = waves * WARP;
    const uint32_t span = (WARP - 1) * stride_words + 1;
    const uint32_t pitch = private_waves ? (span + 31) / 32 * 32 : 0;   /* whole 128-byte lines */
    const std::vector<uint32_t> data = micro_pattern((size_t)(waves - 1) * pitch + span);
    uint32_t *d_data = micro_upload(data);
    uint32_t *d_out = micro_upload(std::vector<uint32_t>(threads, 0));

    char params[256];
    snprintf(params, sizeof(params),
             "\"lane_stride_bytes\":%u,\"reads_per_lane\":%u,\"num_waves\":%u,\"wave_layout\":\"%s\"",
             stride, count, waves, private_waves ? "private" : "shared");
    const double gpu_ms = bench_run_once("strided_access", params, [&]() {
        strided_access<<<1, threads>>>(d_data, d_out, stride_words, pitch, count, 0);
    });

    std::vector<uint32_t> expected(threads);
    for (uint32_t i = 0; i < threads; ++i)
        expected[i] = count * data[(size_t)(i / WARP) * pitch + (size_t)(i % WARP) * stride_words];
    micro_expect("sums", d_out, expected);
    CUDA_CHECK(cudaFree(d_data));
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
