/**
 * tensor_throughput.cu
 *
 * Tensor-core matrix multiply-accumulate instructions on NVIDIA GPUs (native
 * CUDA, inline PTX; there is no HIP counterpart).
 *
 *   op           PTX instruction                              work per issue
 *   hmma_bf16    mma.sync     m16n8k16  bf16 -> f32           one warp
 *   hmma_fp16    mma.sync     m16n8k16  f16  -> f32           one warp
 *   hmma_tf32    mma.sync     m16n8k8   tf32 -> f32           one warp
 *   dmma_f64     mma.sync     m16n8k16  f64                   one warp   (sm_90)
 *   hgmma_bf16   wgmma.mma_async m64n64k16 bf16 -> f32        four warps (sm_90)
 *   hgmma_tf32   wgmma.mma_async m64n64k8  tf32 -> f32        four warps (sm_90)
 *
 * Each thread takes part in ops_per_thread instructions, in one of two modes:
 *
 *   throughput   the instructions rotate over independent accumulators (8 for
 *                mma.sync, 2 for wgmma), so the execution unit is the limit.
 *                wgmma commits and waits once per 16 instructions.
 *   latency      every instruction accumulates into the same registers and
 *                depends on the one before. wgmma commits and waits after
 *                every instruction.
 *
 * mma.sync reads A and B from registers. wgmma reads both from shared memory
 * (128-byte swizzle), which the kernel fills first; that, the loop and the
 * final store are a fixed cost, so use the slope over ops_per_thread.
 *
 * Verification: A is all 1 and B all 1/k, so every instruction adds exactly 1
 * to every element of its accumulator. Each thread stores the sum of its
 * accumulators, which must equal ops_per_thread x (elements per accumulator).
 *
 * Environment variables:
 *   BENCH_PARAM_ops_per_thread      multiple of 16 (or argv[1], default 4096)
 *   BENCH_PARAM_op                  see above (default hmma_bf16)
 *   BENCH_PARAM_mode                throughput | latency (default throughput)
 *   BENCH_PARAM_num_blocks          default 1
 *   BENCH_PARAM_threads_per_block   multiple of 128 (default 256)
 *   BENCH_PARAM_vector_add_warmup   default false
 *
 * Measurement: the selected kernel is launched and timed EXACTLY ONCE per
 * process; rates are derived downstream.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../../common_cuda/bench_timing.h"

#define CUDA_CHECK(call) BENCH_TIMING_CHECK(call)

static const int UNROLL = 16;          /* instructions per loop iteration */

/* 1 when this compilation targets an architecture with the sm_90 instructions. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define HAVE_SM90 1
#else
#define HAVE_SM90 0
#endif

// ---------------------------------------------------------------------------
// mma.sync: A and B in registers, accumulator of 4 values per thread
// ---------------------------------------------------------------------------

#define MMA_HALF(NAME, TYPES, A_BITS, B_BITS)                                  \
    struct NAME {                                                              \
        typedef float T;                                                       \
        __device__ static __forceinline__ void run(float (&d)[4])              \
        {                                                                      \
            const uint32_t a = A_BITS, b = B_BITS;                             \
            asm volatile("mma.sync.aligned." TYPES " {%0,%1,%2,%3}, "          \
                         "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"            \
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])      \
                         : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));    \
        }                                                                      \
    }

/* two values per register: 1 and 1/16 */
MMA_HALF(HmmaBf16, "m16n8k16.row.col.f32.bf16.bf16.f32", 0x3F803F80u, 0x3D803D80u);
MMA_HALF(HmmaFp16, "m16n8k16.row.col.f32.f16.f16.f32", 0x3C003C00u, 0x14001400u);
/* one value per register: 1 and 1/8 */
MMA_HALF(HmmaTf32, "m16n8k8.row.col.f32.tf32.tf32.f32", 0x3F800000u, 0x3E000000u);

struct DmmaF64 {
    typedef double T;
    __device__ static __forceinline__ void run(double (&d)[4])
    {
#if HAVE_SM90
        const double a = 1.0, b = 0.0625;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 {%0,%1,%2,%3}, "
                     "{%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3};\n"
                     : "+d"(d[0]), "+d"(d[1]), "+d"(d[2]), "+d"(d[3])
                     : "d"(a), "d"(a), "d"(a), "d"(a), "d"(a), "d"(a), "d"(a), "d"(a),
                       "d"(b), "d"(b), "d"(b), "d"(b));
#endif
    }
};

template <typename Op>
__device__ __forceinline__ void mma_body(double *out, int ops, int dependent)
{
    typename Op::T d[8][4];
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[c][i] = 0;

    if (dependent) {
        for (int n = 0; n < ops; n += UNROLL) {
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) Op::run(d[0]);
        }
    } else {
        for (int n = 0; n < ops; n += UNROLL) {
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) Op::run(d[u % 8]);
        }
    }

    double sum = 0.0;
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) sum += d[c][i];
    out[(size_t)blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

// ---------------------------------------------------------------------------
// wgmma: A and B in shared memory, accumulator of 32 values per thread
// ---------------------------------------------------------------------------

/* FLAGS: negate (1 = no) for A and B, then transpose for A and B; tf32 has no transpose. */
#define WGMMA_OP(TYPES, FLAGS, d, desc_a, desc_b)                              \
    asm volatile(                                                              \
        "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"                           \
        "wgmma.mma_async.sync.aligned." TYPES " "                              \
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"              \
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "   \
        "%32, %33, p, " FLAGS ";\n}\n"                                        \
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),          \
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),          \
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),     \
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),     \
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),     \
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),     \
          "+f"(d[30]), "+f"(d[31])                                             \
        : "l"(desc_a), "l"(desc_b), "r"(1))

struct HgmmaBf16 {
    static const uint32_t A = 0x3F803F80u, B = 0x3D803D80u;   /* 1 and 1/16 */
    __device__ static __forceinline__ void run(float (&d)[32], uint64_t a, uint64_t b)
    {
#if HAVE_SM90
        WGMMA_OP("m64n64k16.f32.bf16.bf16", "1, 1, 0, 0", d, a, b);
#endif
    }
};

struct HgmmaTf32 {
    static const uint32_t A = 0x3F800000u, B = 0x3E000000u;   /* 1 and 1/8 */
    __device__ static __forceinline__ void run(float (&d)[32], uint64_t a, uint64_t b)
    {
#if HAVE_SM90
        WGMMA_OP("m64n64k8.f32.tf32.tf32", "1, 1", d, a, b);
#endif
    }
};

__device__ __forceinline__ void wgmma_arrive()
{
#if HAVE_SM90
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_commit_and_wait()
{
#if HAVE_SM90
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#endif
}

/* Shared-memory matrix descriptor: 128-byte swizzle (layout 1), 8 rows of 128
 * bytes to the next 8 rows. Address and strides are in units of 16 bytes. */
__device__ __forceinline__ uint64_t smem_desc(const void *p)
{
    const uint64_t addr = (uint64_t)__cvta_generic_to_shared(p);
    return ((addr & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

static const int MATRIX_WORDS = 2048;   /* 64 rows of 128 bytes */

template <typename Op>
__device__ __forceinline__ void wgmma_body(double *out, uint32_t *smem, int ops, int dependent)
{
    for (int i = threadIdx.x; i < MATRIX_WORDS; i += blockDim.x) {
        smem[i] = Op::A;
        smem[MATRIX_WORDS + i] = Op::B;
    }
    __syncthreads();
    const uint64_t a = smem_desc(smem), b = smem_desc(smem + MATRIX_WORDS);

    float d[2][32];
#pragma unroll
    for (int i = 0; i < 32; ++i) d[0][i] = d[1][i] = 0.0f;

    if (dependent) {
        for (int n = 0; n < ops; n += UNROLL) {
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                wgmma_arrive();
                Op::run(d[0], a, b);
                wgmma_commit_and_wait();
            }
        }
    } else {
        for (int n = 0; n < ops; n += UNROLL) {
            wgmma_arrive();
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) Op::run(d[u % 2], a, b);
            wgmma_commit_and_wait();
        }
    }

    double sum = 0.0;
#pragma unroll
    for (int i = 0; i < 32; ++i) sum += (double)d[0][i] + (double)d[1][i];
    out[(size_t)blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

#define MMA_KERNEL(NAME, OP)                                                   \
    __global__ void NAME(double *out, int ops, int dependent)                  \
    {                                                                          \
        mma_body<OP>(out, ops, dependent);                                     \
    }

#define WGMMA_KERNEL(NAME, OP)                                                 \
    __global__ void NAME(double *out, int ops, int dependent)                  \
    {                                                                          \
        __shared__ __align__(1024) uint32_t smem[2 * MATRIX_WORDS];            \
        wgmma_body<OP>(out, smem, ops, dependent);                             \
    }

MMA_KERNEL(hmma_bf16_kernel, HmmaBf16)
MMA_KERNEL(hmma_fp16_kernel, HmmaFp16)
MMA_KERNEL(hmma_tf32_kernel, HmmaTf32)
MMA_KERNEL(dmma_f64_kernel, DmmaF64)
WGMMA_KERNEL(hgmma_bf16_kernel, HgmmaBf16)
WGMMA_KERNEL(hgmma_tf32_kernel, HgmmaTf32)

typedef void (*KernelFunc)(double *, int, int);

struct OpInfo {
    const char *op;
    const char *kernel_name;
    KernelFunc kernel;
    int elements;        /* accumulator values per thread */
    bool sm90;           /* needs compute capability 9.0 */
};

static const OpInfo OPS[] = {
    {"hmma_bf16", "hmma_bf16_kernel", hmma_bf16_kernel, 4, false},
    {"hmma_fp16", "hmma_fp16_kernel", hmma_fp16_kernel, 4, false},
    {"hmma_tf32", "hmma_tf32_kernel", hmma_tf32_kernel, 4, false},
    {"dmma_f64", "dmma_f64_kernel", dmma_f64_kernel, 4, true},
    {"hgmma_bf16", "hgmma_bf16_kernel", hgmma_bf16_kernel, 32, true},
    {"hgmma_tf32", "hgmma_tf32_kernel", hgmma_tf32_kernel, 32, true},
};

static int env_int(const char *name, int fallback)
{
    const char *v = getenv(name);
    return v ? atoi(v) : fallback;
}

int main(int argc, char *argv[])
{
    setvbuf(stdout, NULL, _IOLBF, 0);

    const int ops = env_int("BENCH_PARAM_ops_per_thread", argc >= 2 ? atoi(argv[1]) : 4096);
    const int num_blocks = env_int("BENCH_PARAM_num_blocks", 1);
    const int threads = env_int("BENCH_PARAM_threads_per_block", 256);
    const char *op = getenv("BENCH_PARAM_op") ? getenv("BENCH_PARAM_op") : "hmma_bf16";
    const char *mode = getenv("BENCH_PARAM_mode") ? getenv("BENCH_PARAM_mode") : "throughput";

    const OpInfo *info = NULL;
    for (const OpInfo &o : OPS)
        if (strcmp(o.op, op) == 0) info = &o;
    const bool dependent = strcmp(mode, "latency") == 0;
    if (!info || (!dependent && strcmp(mode, "throughput") != 0)) {
        fprintf(stderr, "Invalid op or mode\n");
        return EXIT_FAILURE;
    }
    /* accumulators stay exact below 2^24 */
    if (ops <= 0 || ops % UNROLL != 0 || ops > (1 << 23)) {
        fprintf(stderr, "ops_per_thread must be a positive multiple of %d, at most 2^23\n", UNROLL);
        return EXIT_FAILURE;
    }

    int device_id = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device_id));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    if (threads <= 0 || threads % 128 != 0 || threads > prop.maxThreadsPerBlock ||
        num_blocks <= 0 || num_blocks > 65535) {
        fprintf(stderr, "threads_per_block must be a multiple of 128 (a warpgroup) within the "
                        "device limit, num_blocks 1 to 65535\n");
        return EXIT_FAILURE;
    }
    if (prop.major < 8 || (info->sm90 && prop.major != 9)) {
        fprintf(stderr, "%s needs compute capability %s, this device is %d.%d\n", op,
                info->sm90 ? "9.0" : "8.0 or later", prop.major, prop.minor);
        return EXIT_FAILURE;
    }
    fprintf(stderr, "Device: %s; %s, %s, %d instructions per thread, %d block(s) of %d threads\n",
            prop.name, op, mode, ops, num_blocks, threads);

    const size_t total = (size_t)num_blocks * threads;
    double *d_out = NULL;
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(double)));

    char params[256];
    snprintf(params, sizeof(params),
             "\"ops_per_thread\":%d,\"op\":\"%s\",\"mode\":\"%s\","
             "\"num_blocks\":%d,\"threads_per_block\":%d",
             ops, op, mode, num_blocks, threads);
    const double gpu_ms = bench_run_once(info->kernel_name, params, [&]() {
        info->kernel<<<num_blocks, threads>>>(d_out, ops, dependent ? 1 : 0);
    });

    std::vector<double> out(total);
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, total * sizeof(double), cudaMemcpyDeviceToHost));
    const double want = (double)ops * info->elements;
    for (size_t i = 0; i < total; ++i) {
        if (out[i] != want) {
            fprintf(stderr, "verification MISMATCH: thread %zu has %.17g, expected %.17g\n",
                    i, out[i], want);
            return EXIT_FAILURE;
        }
    }

    bench_emit_summary(gpu_ms);
    CUDA_CHECK(cudaFree(d_out));
    return EXIT_SUCCESS;
}
