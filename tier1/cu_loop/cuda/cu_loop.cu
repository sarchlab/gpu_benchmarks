/**
 * cu_loop.cu — loops of integer arithmetic on one block, with a chosen number
 * of warps and serial or independent operations. See README.md.
 */

#include "../../../common_cuda/micro.h"

enum Kind { EMPTY, COMPARE, INDEX, ADDRESS };

/* One loop. `one` (1) and `four` (4) are kernel arguments, so the compiler
 * cannot fold a chain of operations into fewer instructions. */
template <Kind KIND, int K, bool INDEPENDENT>
__host__ __device__ __forceinline__ uint32_t loop(uint32_t id, uint32_t rounds, uint32_t one,
                                                  uint32_t four)
{
    uint32_t acc[4] = {id, id, id, id}, count = 0;
    for (uint32_t n = rounds; n > 0; --n) {
#pragma unroll
        for (int j = 0; j < K; ++j) {
            uint32_t &a = acc[INDEPENDENT ? j % 4 : 0];
            if (KIND == INDEX) a = a * one + four;
            if (KIND == ADDRESS) a = ((a << 2) + four) ^ id;
        }
        if (KIND == EMPTY) count = count * one + four;
        if ((KIND == COMPARE || KIND == ADDRESS) && (n & 1)) count += one;
    }
    return acc[0] + acc[1] + acc[2] + acc[3] + count;
}

#define PROGRAMS(X)                                \
    X(loop_only, EMPTY, 0, false)                  \
    X(compare_branch, COMPARE, 0, false)           \
    X(index_serial_k1, INDEX, 1, false)            \
    X(index_serial_k4, INDEX, 4, false)            \
    X(index_independent_k4, INDEX, 4, true)        \
    X(index_serial_k16, INDEX, 16, false)          \
    X(index_independent_k16, INDEX, 16, true)      \
    X(address_serial_k4, ADDRESS, 4, false)        \
    X(address_independent_k4, ADDRESS, 4, true)    \
    X(address_serial_k16, ADDRESS, 16, false)      \
    X(address_independent_k16, ADDRESS, 16, true)

#define X(NAME, KIND, K, INDEPENDENT)                                                        \
    __global__ void cu_loop_##NAME(uint32_t *out, uint32_t rounds, uint32_t one, uint32_t four) \
    {                                                                                        \
        out[threadIdx.x] = loop<KIND, K, INDEPENDENT>(threadIdx.x, rounds, one, four);       \
    }
PROGRAMS(X)
#undef X

struct Program {
    const char *name;
    void (*kernel)(uint32_t *, uint32_t, uint32_t, uint32_t);
    uint32_t (*reference)(uint32_t, uint32_t, uint32_t, uint32_t);
};

static const Program ALL[] = {
#define X(NAME, KIND, K, INDEPENDENT) {#NAME, cu_loop_##NAME, loop<KIND, K, INDEPENDENT>},
    PROGRAMS(X)
#undef X
};

int main()
{
    const uint32_t rounds = micro_uint("rounds", 1024, 1, 1u << 24);
    const uint32_t waves = micro_uint("waves_per_group", 1, 1, 32);
    const char *wanted = getenv("BENCH_PARAM_program");
    const Program *program = NULL;
    for (const Program &p : ALL)
        if (strcmp(p.name, wanted ? wanted : "address_serial_k4") == 0) program = &p;
    if (!program) micro_fail("Invalid BENCH_PARAM_program");

    const uint32_t threads = waves * WARP;
    uint32_t *d_out = micro_upload(std::vector<uint32_t>(threads, 0));
    char params[256];
    snprintf(params, sizeof(params), "\"rounds\":%u,\"waves_per_group\":%u,\"program\":\"%s\"",
             rounds, waves, program->name);
    const double gpu_ms = bench_run_once((std::string("cu_loop_") + program->name).c_str(), params,
                                         [&]() { program->kernel<<<1, threads>>>(d_out, rounds, 1, 4); });

    std::vector<uint32_t> expected(threads);
    for (uint32_t i = 0; i < threads; ++i) expected[i] = program->reference(i, rounds, 1, 4);
    micro_expect("results", d_out, expected);
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
