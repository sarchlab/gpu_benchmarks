/**
 * cu_grid.cu — a fixed amount of integer work per block while the number of
 * blocks grows. See README.md.
 */

#include "../../../common_cuda/micro.h"

static const uint32_t THREADS = 256;
static const uint32_t WARPS = THREADS / WARP;

/* 16 rounds of 4 address calculations. mul (3) and zero (0) are kernel
 * arguments, so the compiler keeps every step. */
template <bool CHECK>
__host__ __device__ __forceinline__ uint32_t work(uint32_t index, uint32_t mul, uint32_t zero)
{
    uint32_t r = 0, errors = 0;
    for (int n = 0; n < 16; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            index += THREADS;
            const uint32_t x = (index << 2) ^ 0x5a5a5a5au;
            r = r * mul + x;
            if (CHECK) errors |= (r + zero) ^ r;
        }
    }
    return r + errors;
}

/* One lane per warp stores its result. */
template <bool CHECK>
__device__ __forceinline__ void grid_body(uint32_t *out, uint32_t mul, uint32_t zero)
{
    const uint32_t index = blockIdx.x * THREADS + threadIdx.x;
    const uint32_t r = work<CHECK>(index, mul, zero);
    if (threadIdx.x % WARP == 0) out[index / WARP] = r;
}

__global__ void cu_grid_empty(uint32_t *out, uint32_t mul, uint32_t zero) {}

__global__ void cu_grid_control_read(uint32_t *out, uint32_t mul, uint32_t zero)
{
    grid_body<true>(out, mul, zero);
}

__global__ void cu_grid_control_write(uint32_t *out, uint32_t mul, uint32_t zero)
{
    grid_body<false>(out, mul, zero);
}

int main()
{
    const uint32_t blocks = micro_uint("workgroups", 1, 1, 65535);
    const std::string program = micro_choice("program", "control_read",
                                             {"empty", "control_read", "control_write"});
    std::vector<uint32_t> expected((size_t)blocks * WARPS, 0);
    uint32_t *d_out = micro_upload(expected);

    char params[256];
    snprintf(params, sizeof(params), "\"workgroups\":%u,\"program\":\"%s\",\"threads_per_block\":%u",
             blocks, program.c_str(), THREADS);
    const double gpu_ms = bench_run_once(("cu_grid_" + program).c_str(), params, [&]() {
        if (program == "empty") cu_grid_empty<<<blocks, THREADS>>>(d_out, 3, 0);
        else if (program == "control_read") cu_grid_control_read<<<blocks, THREADS>>>(d_out, 3, 0);
        else cu_grid_control_write<<<blocks, THREADS>>>(d_out, 3, 0);
    });

    if (program != "empty")
        for (size_t w = 0; w < expected.size(); ++w) expected[w] = work<false>((uint32_t)w * WARP, 3, 0);
    micro_expect("results", d_out, expected);
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
