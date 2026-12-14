/*
 * BabelStream (CUDA): copy, scale, add, triad and dot over n floats.
 *
 * Measurement follows common_cuda/bench_timing.h (the tier1-3 contract): the
 * whole workload runs once per process; with vector_add_warmup on, the clock
 * warmer runs once before it (boosted clock, cold L2); each kernel is launched
 * exactly once inside its own timed bracket (an NVTX "gpubench_timed" range),
 * and one record per kernel is emitted with the summary = their sum.
 * Arrays start as a = 1, b = 2, c = 0 (BabelStream's initial values), so after
 * the sequence a = 8, b = 2, c = 3 and dot = 16 n, which is verified.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include <cuda_runtime.h>
#include "../../common_cuda/bench_timing.h"

#define GPU_CHECK(x) BENCH_TIMING_CHECK(x)

__global__ void copy_kernel(const float* __restrict__ a, float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i];
}

__global__ void scale_kernel(const float* __restrict__ c, float* __restrict__ b, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = s * c[i];
}

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

__global__ void triad_kernel(const float* __restrict__ b, const float* __restrict__ c, float* __restrict__ a, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = b[i] + s * c[i];
}

__global__ void dot_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ partial, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float val = (i < n) ? a[i] * b[i] : 0.0f;
    sdata[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = sdata[0];
}

static void check_all(const char *what, const float *h, int n, float want)
{
    for (int i = 0; i < n; i++) {
        if (fabsf(h[i] - want) > 1e-6f * fabsf(want)) {
            fprintf(stderr, "verification MISMATCH: %s[%d] = %g, expected %g\n", what, i, h[i], want);
            exit(1);
        }
    }
}

int main() {
    setvbuf(stdout, NULL, _IONBF, 0);

    int n = 32 * 1024 * 1024;
    int threads_per_block = 256;
    float scalar = 2.0f;

    /* Read parameters from environment variables */
    const char* env_val;
    env_val = getenv("BENCH_PARAM_n");
    if (env_val) n = atoi(env_val);
    env_val = getenv("BENCH_PARAM_threads_per_block");
    if (env_val) threads_per_block = atoi(env_val);
    env_val = getenv("BENCH_PARAM_scalar");
    if (env_val) scalar = (float)atof(env_val);

    size_t bytes = (size_t)n * sizeof(float);
    float *da, *db, *dc;
    GPU_CHECK(cudaMalloc((void**)&da, bytes));
    GPU_CHECK(cudaMalloc((void**)&db, bytes));
    GPU_CHECK(cudaMalloc((void**)&dc, bytes));

    /* Initialize on host then copy (untimed) */
    float *ha = (float*)malloc(bytes);
    float *hb = (float*)malloc(bytes);
    float *hc = (float*)malloc(bytes);
    for (int i = 0; i < n; i++) { ha[i] = 1.0f; hb[i] = 2.0f; hc[i] = 0.0f; }
    GPU_CHECK(cudaMemcpy(da, ha, bytes, cudaMemcpyHostToDevice));
    GPU_CHECK(cudaMemcpy(db, hb, bytes, cudaMemcpyHostToDevice));
    GPU_CHECK(cudaMemcpy(dc, hc, bytes, cudaMemcpyHostToDevice));

    int blocks = (n + threads_per_block - 1) / threads_per_block;
    float *d_partial;
    GPU_CHECK(cudaMalloc((void**)&d_partial, (size_t)blocks * sizeof(float)));
    float *h_partial = (float*)malloc((size_t)blocks * sizeof(float));

    char params[160];
    snprintf(params, sizeof(params), "\"n\":%d,\"threads_per_block\":%d,\"scalar\":%.6f",
             n, threads_per_block, (double)scalar);

    bench_pass_warm();   /* once, before the sequence: boosted clock, cold L2 */
    bench_timer_t t;
    bench_timer_create(&t);
    bench_lap_t lap[5];
    lap[0] = bench_time_op(&t, [&]() { copy_kernel<<<blocks, threads_per_block>>>(da, dc, n); });
    lap[1] = bench_time_op(&t, [&]() { scale_kernel<<<blocks, threads_per_block>>>(dc, db, scalar, n); });
    lap[2] = bench_time_op(&t, [&]() { add_kernel<<<blocks, threads_per_block>>>(da, db, dc, n); });
    lap[3] = bench_time_op(&t, [&]() { triad_kernel<<<blocks, threads_per_block>>>(db, dc, da, scalar, n); });
    lap[4] = bench_time_op(&t, [&]() {
        dot_kernel<<<blocks, threads_per_block, threads_per_block * sizeof(float)>>>(da, db, d_partial, n);
    });
    bench_timer_destroy(&t);

    /* Verify (untimed). copy: c = a = 1; scale: b = s c = s; add: c = a + b = 1 + s;
     * triad: a = b + s c = s + s (1 + s); dot = n a b. */
    float want_b = scalar;
    float want_c = 1.0f + want_b;
    float want_a = want_b + scalar * want_c;
    GPU_CHECK(cudaMemcpy(ha, da, bytes, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(hb, db, bytes, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(hc, dc, bytes, cudaMemcpyDeviceToHost));
    check_all("a", ha, n, want_a);
    check_all("b", hb, n, want_b);
    check_all("c", hc, n, want_c);
    GPU_CHECK(cudaMemcpy(h_partial, d_partial, (size_t)blocks * sizeof(float), cudaMemcpyDeviceToHost));
    double dot = 0.0, want_dot = (double)want_a * want_b * n;
    for (int j = 0; j < blocks; j++) dot += h_partial[j];
    if (fabs(dot - want_dot) > 1e-5 * want_dot) {
        fprintf(stderr, "verification MISMATCH: dot = %.9g, expected %.9g\n", dot, want_dot);
        return 1;
    }

    static const char *names[5] = {"copy_kernel", "scale_kernel", "add_kernel", "triad_kernel", "dot_kernel"};
    double total = 0.0;
    for (int k = 0; k < 5; k++) {
        bench_emit_iter(names[k], 0, &lap[k], params);
        fprintf(stderr, "%s: gpu = %.3f ms, host = %.3f ms\n", names[k], lap[k].gpu_ms, lap[k].host_ms);
        char buf[32];
        snprintf(buf, sizeof(buf), "%.6f", lap[k].gpu_ms);   /* summary = sum of the printed values */
        total += atof(buf);
    }
    bench_emit_summary(total);

    GPU_CHECK(cudaFree(da)); GPU_CHECK(cudaFree(db)); GPU_CHECK(cudaFree(dc)); GPU_CHECK(cudaFree(d_partial));
    free(ha); free(hb); free(hc); free(h_partial);
    return 0;
}
