/**
 * instruction_cost.cu — a loop of one repeated PTX instruction, chained or on
 * independent accumulators. See README.md.
 */

#include <cmath>

#include "../../../common_cuda/micro.h"

/* An instruction: the operation x = op(x, m, a) on the device and the host,
 * its operands and the start value of a thread. */
#define INSTRUCTION(NAME, TYPE, CONSTRAINT, M, A, START, PTX, HOST)                       \
    struct NAME {                                                                         \
        typedef TYPE T;                                                                   \
        static T m() { return M; }                                                        \
        static T a() { return A; }                                                        \
        __host__ __device__ static __forceinline__ T start(uint32_t tid) { return START; } \
        __device__ static __forceinline__ void run(T &x, T m, T a)                        \
        {                                                                                 \
            asm volatile(PTX : "+" CONSTRAINT(x) : CONSTRAINT(m), CONSTRAINT(a));         \
        }                                                                                 \
        static T host(T x, T m, T a) { return HOST; }                                     \
    };

INSTRUCTION(fma_f32, float, "f", 1.0f, 1.0f, (float)(tid % 8), "fma.rn.f32 %0, %0, %1, %2;", x * m + a)
INSTRUCTION(mul_f32, float, "f", -1.0f, 0.0f, (float)(tid % 8 + 1), "mul.rn.f32 %0, %0, %1;", x * m + 0 * a)
INSTRUCTION(add_f32, float, "f", 0.0f, 1.0f, (float)(tid % 8), "add.rn.f32 %0, %0, %2;", x + a + 0 * m)
INSTRUCTION(fma_f64, double, "d", 1.0, 1.0, (double)(tid % 8), "fma.rn.f64 %0, %0, %1, %2;", x * m + a)
INSTRUCTION(add_f64, double, "d", 0.0, 1.0, (double)(tid % 8), "add.rn.f64 %0, %0, %2;", x + a + 0 * m)
INSTRUCTION(mad_i32, uint32_t, "r", 3u, 1u, tid % 8, "mad.lo.u32 %0, %0, %1, %2;", x * m + a)
/* powers of two, whose reciprocals are exact */
INSTRUCTION(rcp_f32, float, "f", 0.0f, 0.0f, (float)(1u << (tid % 8)), "rcp.approx.ftz.f32 %0, %0;",
            1.0f / x + 0 * (m + a))
/* two instructions: to float and back */
INSTRUCTION(cvt_i32_f32, uint32_t, "r", 0u, 0u, tid + 1,
            "{ .reg .f32 f; cvt.rn.f32.u32 f, %0; cvt.rzi.u32.f32 %0, f; }", x + 0 * (m + a))

static const int ACCUMULATORS = 8;

template <typename Op, bool CHAINED, int K>
__device__ __forceinline__ void repeat(typename Op::T *acc, uint32_t iterations, typename Op::T m,
                                       typename Op::T a)
{
    for (uint32_t i = 0; i < iterations; ++i) {
#pragma unroll
        for (int j = 0; j < K; ++j) Op::run(acc[CHAINED ? 0 : j % ACCUMULATORS], m, a);
    }
}

template <typename Op, bool CHAINED>
__device__ __forceinline__ void body(double *out, uint32_t iterations, uint32_t k,
                                     typename Op::T m, typename Op::T a)
{
    typename Op::T acc[ACCUMULATORS];
#pragma unroll
    for (int j = 0; j < ACCUMULATORS; ++j) acc[j] = Op::start(threadIdx.x);
    switch (k) {
    case 1: repeat<Op, CHAINED, 1>(acc, iterations, m, a); break;
    case 2: repeat<Op, CHAINED, 2>(acc, iterations, m, a); break;
    case 4: repeat<Op, CHAINED, 4>(acc, iterations, m, a); break;
    case 8: repeat<Op, CHAINED, 8>(acc, iterations, m, a); break;
    case 16: repeat<Op, CHAINED, 16>(acc, iterations, m, a); break;
    case 32: repeat<Op, CHAINED, 32>(acc, iterations, m, a); break;
    }
    double sum = 0;
#pragma unroll
    for (int j = 0; j < ACCUMULATORS; ++j) sum += (double)acc[j];
    out[threadIdx.x] = sum;
}

#define INSTRUCTIONS(X) \
    X(fma_f32) X(mul_f32) X(add_f32) X(fma_f64) X(add_f64) X(mad_i32) X(rcp_f32) X(cvt_i32_f32)

#define X(OP)                                                                                       \
    __global__ void ic_##OP##_chained(double *out, uint32_t iterations, uint32_t k, OP::T m, OP::T a) \
    {                                                                                               \
        body<OP, true>(out, iterations, k, m, a);                                                   \
    }                                                                                               \
    __global__ void ic_##OP##_independent(double *out, uint32_t iterations, uint32_t k, OP::T m, OP::T a) \
    {                                                                                               \
        body<OP, false>(out, iterations, k, m, a);                                                  \
    }                                                                                               \
    static void launch_##OP(bool chained, uint32_t threads, double *out, uint32_t n, uint32_t k)    \
    {                                                                                               \
        if (chained) ic_##OP##_chained<<<1, threads>>>(out, n, k, OP::m(), OP::a());                \
        else ic_##OP##_independent<<<1, threads>>>(out, n, k, OP::m(), OP::a());                    \
    }
INSTRUCTIONS(X)
#undef X

/* The sum a thread must store. */
template <typename Op>
static double reference(uint32_t tid, bool chained, uint32_t iterations, uint32_t k)
{
    double sum = 0;
    for (uint32_t j = 0; j < (uint32_t)ACCUMULATORS; ++j) {
        const uint32_t per_iteration = chained ? (j == 0 ? k : 0) : (k + ACCUMULATORS - 1 - j) / ACCUMULATORS;
        typename Op::T x = Op::start(tid);
        for (uint64_t n = (uint64_t)iterations * per_iteration; n > 0; --n)
            x = Op::host(x, Op::m(), Op::a());
        sum += (double)x;
    }
    return sum;
}

struct Instruction {
    const char *name;
    void (*launch)(bool, uint32_t, double *, uint32_t, uint32_t);
    double (*reference)(uint32_t, bool, uint32_t, uint32_t);
};

static const Instruction ALL[] = {
#define X(OP) {#OP, launch_##OP, reference<OP>},
    INSTRUCTIONS(X)
#undef X
};

int main()
{
    const uint32_t iterations = micro_uint("iterations", 1024, 1, 1u << 18);
    const uint32_t k = std::stoul(micro_choice("ops_per_iter", "8", {"1", "2", "4", "8", "16", "32"}));
    const uint32_t threads = micro_uint("threads_per_block", 32, 1, 1024);
    const bool chained = micro_choice("dependency", "chained", {"chained", "independent"}) == "chained";
    const char *wanted = getenv("BENCH_PARAM_instruction");
    const Instruction *op = NULL;
    for (const Instruction &i : ALL)
        if (strcmp(i.name, wanted ? wanted : "rcp_f32") == 0) op = &i;
    if (!op) micro_fail("Invalid BENCH_PARAM_instruction");
    /* the float accumulators count exactly up to 2^24 */
    if ((uint64_t)iterations * k >= (1u << 24) - 8) micro_fail("iterations * ops_per_iter is too large");

    double *d_out = micro_upload(std::vector<double>(threads, 0.0));
    const std::string kernel = std::string("ic_") + op->name + (chained ? "_chained" : "_independent");
    char params[256];
    snprintf(params, sizeof(params),
             "\"iterations\":%u,\"ops_per_iter\":%u,\"threads_per_block\":%u,\"dependency\":\"%s\","
             "\"instruction\":\"%s\"",
             iterations, k, threads, chained ? "chained" : "independent", op->name);
    const double gpu_ms = bench_run_once(kernel.c_str(), params, [&]() {
        op->launch(chained, threads, d_out, iterations, k);
    });

    const std::vector<double> out = micro_download(d_out, threads);
    for (uint32_t i = 0; i < threads; ++i) {
        const double want = op->reference(i, chained, iterations, k);
        if (!(std::fabs(out[i] - want) <= 1e-5 * std::fabs(want)))
            micro_fail("verification MISMATCH: thread " + std::to_string(i) + " has " +
                       std::to_string(out[i]) + ", expected " + std::to_string(want));
    }
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
