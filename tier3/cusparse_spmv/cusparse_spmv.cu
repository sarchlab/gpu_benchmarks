// cusparse_spmv.cu — CSR Sparse Matrix-Vector Multiply benchmark
//   using cuSPARSE (NVIDIA) vendor library APIs.
//
// Computes: y = A * x
//   where A is a synthetic CSR sparse matrix with exactly NNZ_PER_ROW non-zeros per row.
//
// Parameters (from env vars BENCH_PARAM_*):
//   num_rows    — number of rows (and columns) in the square sparse matrix
//   nnz_per_row — non-zeros per row
//   warmup      — warmup iterations
//
// Metrics:
//   GB/s   = NNZ * 12.0 / time_s / 1e9
//   GFLOPS = 2.0 * NNZ  / time_s / 1e9
//
// Output (stdout): JSON-lines protocol
// Output (stderr): device info, per-iteration times, verification result
//
// Build:
//   CUDA:  nvcc -O3 -std=c++14 cusparse_spmv.cu -lcusparse -o cusparse_spmv

#include <stdio.h>
#include <cstdint>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <float.h>

// ---------------------------------------------------------------------------
// Platform headers and macros
// ---------------------------------------------------------------------------

#include <cusparse.h>
#include <cuda_runtime.h>
#include "../../common_cuda/bench_timing.h"

#define CUDA_CHECK(x) do {                                                 \
    cudaError_t _e = (x);                                                  \
    if (_e != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                cudaGetErrorString(_e), __FILE__, __LINE__);               \
        exit(1);                                                           \
    }                                                                      \
} while (0)

#define SP_CHECK(x) do {                                                   \
    cusparseStatus_t _e = (x);                                             \
    if (_e != CUSPARSE_STATUS_SUCCESS) {                                   \
        fprintf(stderr, "cuSPARSE error %d at %s:%d\n",                   \
                (int)_e, __FILE__, __LINE__);                              \
        exit(1);                                                           \
    }                                                                      \
} while (0)

#define KERNEL_NAME "cusparseSpMV"


// ---------------------------------------------------------------------------
// CPU SpMV reference for correctness verification
// ---------------------------------------------------------------------------

static void cpu_spmv(int num_rows, const int *row_ptr, const int *col_idx,
                     const float *values, const float *x, float *y)
{
    for (int i = 0; i < num_rows; i++) {
        float s = 0.0f;
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++)
            s += values[k] * x[col_idx[k]];
        y[i] = s;
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    // -----------------------------------------------------------------------
    // Default parameters (overridden by BENCH_PARAM_* env vars)
    // -----------------------------------------------------------------------
    int num_rows    = 16384;
    int nnz_per_row = 32;
    int warmup      = 0;
    const char *env_val;
    env_val = getenv("BENCH_PARAM_num_rows");
    if (env_val) num_rows = atoi(env_val);
    env_val = getenv("BENCH_PARAM_nnz_per_row");
    if (env_val) nnz_per_row = atoi(env_val);
    const int num_cols = num_rows;
    const int nnz      = num_rows * nnz_per_row;

    // -----------------------------------------------------------------------
    // Allocate host arrays
    // -----------------------------------------------------------------------
    int   *h_row_ptr = (int *)  malloc((size_t)(num_rows + 1) * sizeof(int));
    int   *h_col_idx = (int *)  malloc((size_t)nnz            * sizeof(int));
    float *h_values  = (float *)malloc((size_t)nnz            * sizeof(float));
    float *h_x       = (float *)malloc((size_t)num_cols       * sizeof(float));
    float *h_y       = (float *)malloc((size_t)num_rows       * sizeof(float));
    float *h_y_ref   = (float *)malloc((size_t)num_rows       * sizeof(float));

    if (!h_row_ptr || !h_col_idx || !h_values || !h_x || !h_y || !h_y_ref) {
        fprintf(stderr, "Host allocation failed\n");
        return EXIT_FAILURE;
    }

    // -----------------------------------------------------------------------
    // Build CSR matrix: exactly nnz_per_row non-zeros per row
    // -----------------------------------------------------------------------
    srand(42);
    for (int i = 0; i <= num_rows; i++)
        h_row_ptr[i] = i * nnz_per_row;

    for (int k = 0; k < nnz; k++) {
        h_col_idx[k] = rand() % num_cols;
        h_values[k]  = (float)rand() / (float)RAND_MAX;
    }
    for (int i = 0; i < num_cols; i++)
        h_x[i] = (float)rand() / (float)RAND_MAX;

    // -----------------------------------------------------------------------
    // Platform-specific device setup, memory, SpMV execution
    // -----------------------------------------------------------------------

    float alpha = 1.0f;
    float beta  = 0.0f;

    // -------------------------------------------------------------------
    // CUDA / cuSPARSE path
    // -------------------------------------------------------------------
    {
        int device_id = 0;
        CUDA_CHECK(cudaGetDevice(&device_id));
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
        fprintf(stderr, "Platform: cuSPARSE\n");
        fprintf(stderr, "Device: %s (id=%d)\n", prop.name, device_id);
    }
    fprintf(stderr, "Rows: %d  |  NNZ_per_row: %d  |  Total NNZ: %d\n"
                    "Warmup: %d\n\n",
            num_rows, nnz_per_row, nnz, warmup);

    // Device allocations
    int   *d_row_ptr;
    int   *d_col_idx;
    float *d_values;
    float *d_x;
    float *d_y;

    CUDA_CHECK(cudaMalloc(&d_row_ptr, (size_t)(num_rows + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_idx, (size_t)nnz            * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_values,  (size_t)nnz            * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x,       (size_t)num_cols       * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,       (size_t)num_rows       * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_row_ptr, h_row_ptr,
                          (size_t)(num_rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, h_col_idx,
                          (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_values,  h_values,
                          (size_t)nnz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x,
                          (size_t)num_cols * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y, 0, (size_t)num_rows * sizeof(float)));

    // Create cuSPARSE handle
    cusparseHandle_t sp_handle;
    SP_CHECK(cusparseCreate(&sp_handle));

    // Create CSR matrix descriptor (modern API, CUDA 11+)
    cusparseSpMatDescr_t mat_A;
    SP_CHECK(cusparseCreateCsr(
        &mat_A,
        (int64_t)num_rows, (int64_t)num_cols, (int64_t)nnz,
        d_row_ptr, d_col_idx, d_values,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));

    // Create dense vector descriptors
    cusparseDnVecDescr_t vec_x, vec_y;
    SP_CHECK(cusparseCreateDnVec(&vec_x, (int64_t)num_cols, d_x, CUDA_R_32F));
    SP_CHECK(cusparseCreateDnVec(&vec_y, (int64_t)num_rows, d_y, CUDA_R_32F));

    // Query workspace size
    size_t buffer_sz = 0;
    SP_CHECK(cusparseSpMV_bufferSize(
        sp_handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, mat_A, vec_x, &beta, vec_y,
        CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT,
        &buffer_sz));

    void *d_buffer = NULL;
    if (buffer_sz > 0)
        CUDA_CHECK(cudaMalloc(&d_buffer, buffer_sz));

    // Timing events

    // Warmup
    for (int w = 0; w < warmup; w++) {
        SP_CHECK(cusparseSpMV(
            sp_handle,
            CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, mat_A, vec_x, &beta, vec_y,
            CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT,
            d_buffer));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed iteration
    float total_ms_f = 0.0f;
    /* Timed bracket (common_cuda/bench_timing.h): optional cold-cache clock
     * warmer, then the single library call inside an NVTX "gpubench_timed"
     * range so nsys/ncu keep only its kernels. */
    if (bench_vector_add_warmup()) bench_warmer_run();
    bench_timer_t bench_timer;
    bench_timer_create(&bench_timer);
    bench_lap_begin(&bench_timer, 0);
    SP_CHECK(cusparseSpMV(
        sp_handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, mat_A, vec_x, &beta, vec_y,
        CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT,
        d_buffer));
    bench_lap_t bench_lap = bench_lap_end(&bench_timer, 0);
    bench_timer_destroy(&bench_timer);
    total_ms_f = (float)bench_lap.gpu_ms;

    // Copy result back
    CUDA_CHECK(cudaMemcpy(h_y, d_y, (size_t)num_rows * sizeof(float),
                          cudaMemcpyDeviceToHost));

    // Verify
    cpu_spmv(num_rows, h_row_ptr, h_col_idx, h_values, h_x, h_y_ref);
    bool pass = true;
    int check_n = 32;
    for (int i = 0; i < check_n; i++) {
        float ref = h_y_ref[i];
        float rel = fabsf(h_y[i] - ref) / (fabsf(ref) + 1e-6f);
        if (rel > 1e-4f) {
            fprintf(stderr, "MISMATCH y[%d]: gpu=%.6f cpu=%.6f rel=%.4e\n",
                    i, h_y[i], ref, rel);
            pass = false;
        }
    }
    fprintf(stderr, "Correctness check (first %d elements): %s\n\n",
            check_n, pass ? "PASS" : "FAIL");

    // Statistics
    double avg_ms = (double)total_ms_f;
    double time_s = avg_ms * 1e-3;
    double gbps   = (double)nnz * 12.0 / time_s / 1e9;
    double gflops = 2.0 * (double)nnz / time_s / 1e9;

    fprintf(stderr,
            "GB/s: %.2f  GFLOPS: %.2f  (%.4f ms)\n",
            gbps, gflops, avg_ms);

    // JSON-lines: kernel event
    printf("{\"type\":\"kernel\",\"name\":\"%s\",\"time_ms\":%.6f,"
           "\"params\":{\"num_rows\":%d,\"nnz_per_row\":%d,\"warmup\":%d}}\n",
           KERNEL_NAME, avg_ms, num_rows, nnz_per_row, warmup);

    // JSON-lines: summary event
    printf("{\"type\":\"summary\",\"total_time_ms\":%.6f,"
           "\"metrics\":[{\"name\":\"GB/s\",\"value\":%.2f},{\"name\":\"GFLOPS\",\"value\":%.2f}]}\n",
           avg_ms, gbps, gflops);

    // Cleanup
    if (d_buffer) cudaFree(d_buffer);
    cusparseDestroySpMat(mat_A);
    cusparseDestroyDnVec(vec_x);
    cusparseDestroyDnVec(vec_y);
    cusparseDestroy(sp_handle);
    cudaFree(d_row_ptr);
    cudaFree(d_col_idx);
    cudaFree(d_values);
    cudaFree(d_x);
    cudaFree(d_y);

    free(h_row_ptr); free(h_col_idx); free(h_values);
    free(h_x); free(h_y); free(h_y_ref);
    return pass ? EXIT_SUCCESS : EXIT_FAILURE;

}
