/**
 * grouped_memory_access.cu — one warp issues groups of K loads (or stores) and
 * waits for the data after each group. All lanes of an instruction access the
 * same dword. See README.md.
 */

#include "../../../common_cuda/micro.h"

static const uint32_t RING_BYTES = 512 * 1024;

#define RING_WORD(g, j) ((((g) * group_stride + (j) * instruction_stride) % RING_BYTES) / 4)

template <int K>
__device__ __forceinline__ void load_body(const uint32_t *data, uint32_t *out, uint32_t groups,
                                          uint32_t group_stride, uint32_t instruction_stride,
                                          uint32_t zero)
{
    uint32_t sum = 0;
    for (uint32_t g = 0; g < groups; ++g) {
        uint32_t v[K], got = 0;
#pragma unroll
        for (int j = 0; j < K; ++j) v[j] = data[RING_WORD(g, j)];
#pragma unroll
        for (int j = 0; j < K; ++j) got += v[j];
        sum += got;
        data += got & zero;
    }
    out[threadIdx.x] = sum;
}

template <int K>
__device__ __forceinline__ void store_body(uint32_t *data, uint32_t groups, uint32_t group_stride,
                                           uint32_t instruction_stride)
{
    for (uint32_t g = 0; g < groups; ++g) {
#pragma unroll
        for (int j = 0; j < K; ++j) micro_store(data + RING_WORD(g, j), g + 1);
    }
}

#define FOR_EACH_K(X) X(1) X(2) X(3) X(4) X(6) X(8) X(12) X(16) X(24) X(32)

__global__ void vmem_load(const uint32_t *data, uint32_t *out, uint32_t groups, uint32_t k,
                          uint32_t group_stride, uint32_t instruction_stride, uint32_t zero)
{
    switch (k) {
#define X(K) case K: load_body<K>(data, out, groups, group_stride, instruction_stride, zero); break;
    FOR_EACH_K(X)
#undef X
    }
}

__global__ void vmem_store(uint32_t *data, uint32_t groups, uint32_t k, uint32_t group_stride,
                           uint32_t instruction_stride)
{
    switch (k) {
#define X(K) case K: store_body<K>(data, groups, group_stride, instruction_stride); break;
    FOR_EACH_K(X)
#undef X
    }
}

int main()
{
    const uint32_t k = std::stoul(micro_choice("ops_per_group", "1",
        {"1", "2", "3", "4", "6", "8", "12", "16", "24", "32"}));
    const uint32_t groups = micro_uint("num_groups", 256, 1, 1u << 16);
    const uint32_t instruction_stride = std::stoul(micro_choice("instruction_stride_bytes", "128",
        {"0", "4", "8", "16", "128"}));
    const uint32_t group_stride = std::stoul(micro_choice("group_stride_bytes", "8192", {"0", "8192"}));
    const bool load = micro_choice("operation", "load", {"load", "store"}) == "load";

    std::vector<uint32_t> data = micro_pattern(RING_BYTES / 4), sums(WARP, 0);
    uint32_t *d_data = micro_upload(data), *d_out = micro_upload(sums);

    char params[256];
    snprintf(params, sizeof(params),
             "\"ops_per_group\":%u,\"num_groups\":%u,\"instruction_stride_bytes\":%u,"
             "\"group_stride_bytes\":%u,\"operation\":\"%s\"",
             k, groups, instruction_stride, group_stride, load ? "load" : "store");
    const double gpu_ms = bench_run_once(load ? "vmem_load" : "vmem_store", params, [&]() {
        if (load)
            vmem_load<<<1, WARP>>>(d_data, d_out, groups, k, group_stride, instruction_stride, 0);
        else
            vmem_store<<<1, WARP>>>(d_data, groups, k, group_stride, instruction_stride);
    });

    uint32_t sum = 0;
    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t j = 0; j < k; ++j) {
            if (load) sum += data[RING_WORD(g, j)];
            else data[RING_WORD(g, j)] = g + 1;
        }
    }
    micro_expect("sums", d_out, std::vector<uint32_t>(WARP, sum));
    micro_expect("data", d_data, data);
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
