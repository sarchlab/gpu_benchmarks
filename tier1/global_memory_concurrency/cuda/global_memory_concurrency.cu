/**
 * global_memory_concurrency.cu — every dword of a buffer is read or written
 * once by a chosen number of blocks, one 128-byte line per warp instruction.
 * The control kernels do the same arithmetic without the accesses. See README.md.
 */

#include "../../../common_cuda/micro.h"

static const uint32_t THREADS = 256;
static const uint32_t BUNDLE = 5;

__host__ __device__ __forceinline__ uint32_t pattern(uint32_t i) { return i ^ 0x5a5a5a5au; }

/* Up to BUNDLE independent reads, then the check of their values. */
template <bool LOAD>
__device__ __forceinline__ void read_body(const uint32_t *data, uint32_t *out, uint32_t words,
                                          uint32_t first_limit, uint32_t step, uint32_t zero)
{
    const uint32_t id = blockIdx.x * THREADS + threadIdx.x;
    uint32_t errors = 0;
    if (id < first_limit) {
        for (uint32_t i = id; i < words; i += BUNDLE * step) {
            uint32_t v[BUNDLE];
#pragma unroll
            for (uint32_t b = 0; b < BUNDLE; ++b) {
                const uint32_t at = i + b * step;
                v[b] = pattern(at);
                if (at < words) v[b] = LOAD ? data[at] : pattern(at) + zero;
            }
#pragma unroll
            for (uint32_t b = 0; b < BUNDLE; ++b) errors |= v[b] ^ pattern(i + b * step);
        }
    }
    out[id] = errors;
}

__global__ void global_memory_read(const uint32_t *data, uint32_t *out, uint32_t words,
                                   uint32_t first_limit, uint32_t step, uint32_t zero)
{
    read_body<true>(data, out, words, first_limit, step, zero);
}

__global__ void global_memory_control_read(const uint32_t *data, uint32_t *out, uint32_t words,
                                           uint32_t first_limit, uint32_t step, uint32_t zero)
{
    read_body<false>(data, out, words, first_limit, step, zero);
}

__global__ void global_memory_write(uint32_t *data, uint32_t *out, uint32_t words,
                                    uint32_t first_limit, uint32_t step)
{
    const uint32_t id = blockIdx.x * THREADS + threadIdx.x;
    if (id < first_limit)
        for (uint32_t i = id; i < words; i += step) micro_store(data + i, pattern(i));
    out[id] = 0;
}

__global__ void global_memory_control_write(uint32_t *out, uint32_t words, uint32_t first_limit,
                                            uint32_t step, uint32_t zero)
{
    const uint32_t id = blockIdx.x * THREADS + threadIdx.x;
    uint32_t any = 0;
    if (id < first_limit)
        for (uint32_t i = id; i < words; i += step) any |= pattern(i) & zero;
    out[id] = any;
}

int main()
{
    const uint32_t bytes = micro_uint("payload_bytes", 65536, 65536, 1u << 28);
    const std::string grid = micro_choice("grid", "fixed256", {"fixed8", "fixed64", "fixed256", "cfd5"});
    const std::string op = micro_choice("operation", "read",
                                        {"read", "write", "control_read", "control_write"});
    if (bytes % 4) micro_fail("payload_bytes must be a multiple of 4");
    const uint32_t words = bytes / 4;
    uint32_t blocks, first_limit, step;
    if (grid == "cfd5") {
        /* five field planes, each a whole number of warps */
        step = (words + 5 * WARP - 1) / (5 * WARP) * WARP;
        first_limit = step;
        blocks = (step + THREADS - 1) / THREADS;
    } else {
        blocks = std::stoul(grid.substr(5));
        step = blocks * THREADS;
        first_limit = words;
    }

    std::vector<uint32_t> data(words, 0xffffffffu);
    if (op == "read")
        for (uint32_t i = 0; i < words; ++i) data[i] = pattern(i);
    uint32_t *d_data = micro_upload(data);
    uint32_t *d_out = micro_upload(std::vector<uint32_t>((size_t)blocks * THREADS, 1));

    const std::string name = "global_memory_" + op;
    char params[256];
    snprintf(params, sizeof(params),
             "\"payload_bytes\":%u,\"grid\":\"%s\",\"operation\":\"%s\",\"num_blocks\":%u,"
             "\"threads_per_block\":%u", bytes, grid.c_str(), op.c_str(), blocks, THREADS);
    const double gpu_ms = bench_run_once(name.c_str(), params, [&]() {
        if (op == "read")
            global_memory_read<<<blocks, THREADS>>>(d_data, d_out, words, first_limit, step, 0);
        else if (op == "write")
            global_memory_write<<<blocks, THREADS>>>(d_data, d_out, words, first_limit, step);
        else if (op == "control_read")
            global_memory_control_read<<<blocks, THREADS>>>(d_data, d_out, words, first_limit, step, 0);
        else
            global_memory_control_write<<<blocks, THREADS>>>(d_out, words, first_limit, step, 0);
    });

    if (op == "write")
        for (uint32_t i = 0; i < words; ++i) data[i] = pattern(i);
    micro_expect("status", d_out, std::vector<uint32_t>((size_t)blocks * THREADS, 0));
    micro_expect("data", d_data, data);
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
