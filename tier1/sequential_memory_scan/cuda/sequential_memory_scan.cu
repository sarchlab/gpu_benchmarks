/**
 * sequential_memory_scan.cu — one thread reads the first dword of every
 * 128-byte line in order, after a chosen history of accesses. See README.md.
 */

#include "../../../common_cuda/micro.h"

static const uint32_t LINE_WORDS = 32;
static const uint32_t B_BYTES = 1u << 20;

__device__ __forceinline__ void scan(const uint32_t *data, uint32_t *out, uint32_t lines,
                                     uint32_t zero)
{
    uint32_t sum = 0;
    for (uint32_t i = 0; i < lines; ++i) {
        const uint32_t v = *data;
        sum += v;
        data += LINE_WORDS + (v & zero);
    }
    *out = sum;
}

__global__ void sequential_scan_read(const uint32_t *data, uint32_t *out, uint32_t lines,
                                     uint32_t zero)
{
    scan(data, out, lines, zero);
}

/* The untimed first read: the same code under its own name. */
__global__ void sequential_scan_prep(const uint32_t *data, uint32_t *out, uint32_t lines,
                                     uint32_t zero)
{
    scan(data, out, lines, zero);
}

__global__ void sequential_scan_write(uint32_t *data, uint32_t lines)
{
    for (uint32_t i = 0; i < lines; ++i) micro_store(data + (size_t)i * LINE_WORDS, 2);
}

int main()
{
    const uint32_t bytes = micro_uint("array_bytes", 1u << 20, 4096, 1u << 30);
    const std::string condition = micro_choice("condition", "after_read",
        {"after_h2d", "after_read", "after_read_write", "after_read_write_b", "after_read_h2d_a",
         "after_read_h2d_b"});
    if (bytes % 128) micro_fail("array_bytes must be a multiple of 128");
    const uint32_t lines = bytes / 128;
    const bool copies = condition == "after_read_h2d_a" || condition == "after_read_h2d_b";
    const std::vector<uint32_t> ones(bytes / 4, 1), ones_b(B_BYTES / 4, 1);
    const std::vector<uint32_t> twos(condition == "after_read_h2d_a" ? bytes / 4 : B_BYTES / 4, 2);

    uint32_t *d_a = NULL, *d_b = NULL;
    uint32_t *d_out = micro_upload(std::vector<uint32_t>(2, 0));
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, B_BYTES));

    /* The warmer runs before the copies, so that only they precede the reads. */
    bench_pass_warm();
    CUDA_CHECK(cudaMemcpy(d_b, ones_b.data(), B_BYTES, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, ones.data(), bytes, cudaMemcpyHostToDevice));
    if (condition != "after_h2d") sequential_scan_prep<<<1, 1>>>(d_a, d_out, lines, 0);
    if (condition == "after_read_write") sequential_scan_write<<<1, 1>>>(d_a, lines);
    if (condition == "after_read_write_b") sequential_scan_write<<<1, 1>>>(d_b, B_BYTES / 128);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (copies)
        CUDA_CHECK(cudaMemcpy(condition == "after_read_h2d_a" ? d_a : d_b, twos.data(),
                              twos.size() * 4, cudaMemcpyHostToDevice));

    bench_timer_t timer;
    bench_timer_create(&timer);
    const bench_lap_t lap = bench_time_op(&timer, [&]() {
        sequential_scan_read<<<1, 1>>>(d_a, d_out + 1, lines, 0);
    });
    bench_timer_destroy(&timer);

    const bool changed = condition == "after_read_write" || condition == "after_read_h2d_a";
    micro_expect("sums", d_out, {condition == "after_h2d" ? 0 : lines, changed ? 2 * lines : lines});
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));

    char params[256];
    snprintf(params, sizeof(params),
             "\"array_bytes\":%u,\"condition\":\"%s\",\"num_dwords\":%u,\"stride_bytes\":128",
             bytes, condition.c_str(), lines);
    bench_emit_iter("sequential_scan_read", 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
    return EXIT_SUCCESS;
}
