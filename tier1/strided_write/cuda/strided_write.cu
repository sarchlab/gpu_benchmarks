/**
 * strided_write.cu — repeated 4-byte warp stores whose lanes are a fixed
 * number of bytes apart. See README.md.
 */

#include "../../../common_cuda/micro.h"

__global__ void strided_store(uint32_t *data, uint32_t stride_words, uint32_t pitch_words,
                              uint32_t count)
{
    const uint32_t lane = threadIdx.x % WARP;
    uint32_t *p = data + (size_t)(threadIdx.x / WARP) * pitch_words + (size_t)lane * stride_words;
    for (uint32_t r = 0; r < count; ++r) micro_store(p, (lane << 16) + r);
}

int main()
{
    const uint32_t stride = micro_uint("lane_stride_bytes", 4, 0, 1u << 20);
    const uint32_t count = micro_uint("writes_per_lane", 512, 1, 1u << 16);
    const uint32_t waves = micro_uint("num_waves", 1, 1, 32);
    const bool private_waves = micro_choice("wave_layout", "shared", {"shared", "private"}) == "private";
    if (stride % 4) micro_fail("lane_stride_bytes must be a multiple of 4");

    const uint32_t stride_words = stride / 4, threads = waves * WARP;
    const uint32_t span = (WARP - 1) * stride_words + 1;
    const uint32_t pitch = private_waves ? (span + 31) / 32 * 32 : 0;
    std::vector<uint32_t> expected((size_t)(waves - 1) * pitch + span, 0xffffffffu);
    uint32_t *d_data = micro_upload(expected);

    char params[256];
    snprintf(params, sizeof(params),
             "\"lane_stride_bytes\":%u,\"writes_per_lane\":%u,\"num_waves\":%u,\"wave_layout\":\"%s\"",
             stride, count, waves, private_waves ? "private" : "shared");
    const double gpu_ms = bench_run_once("strided_store", params, [&]() {
        strided_store<<<1, threads>>>(d_data, stride_words, pitch, count);
    });

    const std::vector<uint32_t> actual = micro_download(d_data, expected.size());
    if (stride == 0) {
        /* all lanes of a warp store to one word: any of them may be last */
        for (uint32_t w = 0; w < (private_waves ? waves : 1); ++w) {
            const uint32_t v = actual[(size_t)w * pitch];
            if ((v & 0xffff) != count - 1 || (v >> 16) >= WARP) micro_fail("verification MISMATCH");
            expected[(size_t)w * pitch] = v;
        }
    } else {
        for (uint32_t i = 0; i < threads; ++i)
            expected[(size_t)(i / WARP) * pitch + (size_t)(i % WARP) * stride_words] =
                ((i % WARP) << 16) + count - 1;
    }
    if (actual != expected) micro_fail("verification MISMATCH");
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
