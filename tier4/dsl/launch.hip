// The measured kernels are loaded from the compiler artifacts, never recompiled here.
#include "../../common_hip/cdna_arch.h"
#include "../../common_hip/bench_warmup.h"
#include <cstring>

__global__ void lt_begin() {}
__global__ void lt_end() {}

extern "C" {
void check_device() {
    hipDeviceProp_t props{};
    BENCH_WARMUP_CHECK(hipGetDeviceProperties(&props, 0));
    if (!bench_cdna_arch(props.gcnArchName) || props.warpSize != 64) {
        std::fputs("Requires gfx942 or gfx950 wave64\n", stderr);
        std::exit(EXIT_FAILURE);
    }
    if (bench_vector_add_warmup()) bench_warmer_init();
}

void* allocate(size_t bytes) {
    void *ptr = nullptr;
    BENCH_WARMUP_CHECK(hipMalloc(&ptr, bytes));
    return ptr;
}

void release_buffer(void *ptr) {
    BENCH_WARMUP_CHECK(hipFree(ptr));
}

void upload(void *dst, const void *src, size_t bytes) {
    BENCH_WARMUP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
}

void reset_buffer(void *ptr, size_t bytes) {
    BENCH_WARMUP_CHECK(hipMemset(ptr, 0, bytes));
}

void download(void *dst, const void *src, size_t bytes) {
    BENCH_WARMUP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost));
}

hipFunction_t bind_object(const void *object, const char *symbol, hipModule_t *module) {
    BENCH_WARMUP_CHECK(hipModuleLoadData(module, object));
    hipFunction_t fn = nullptr;
    BENCH_WARMUP_CHECK(hipModuleGetFunction(&fn, *module, symbol));
    return fn;
}

void unload_object(hipModule_t module) {
    BENCH_WARMUP_CHECK(hipModuleUnload(module));
}

void start_sample() {
    BENCH_WARMUP_CHECK(hipDeviceSynchronize());
    if (bench_vector_add_warmup()) bench_warmer_run();
    lt_begin<<<1, 1>>>();
    BENCH_WARMUP_CHECK(hipDeviceSynchronize());
}

void dispatch_kernel(hipFunction_t fn, unsigned x, unsigned y, unsigned z,
                     unsigned threads, unsigned lds, void *args, size_t bytes) {
    void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, args, HIP_LAUNCH_PARAM_BUFFER_SIZE,
                      &bytes, HIP_LAUNCH_PARAM_END};
    BENCH_WARMUP_CHECK(hipModuleLaunchKernel(fn, x, y, z, threads, 1, 1, lds,
                                            nullptr, nullptr, config));
}

void finish_sample() {
    BENCH_WARMUP_CHECK(hipDeviceSynchronize());
    lt_end<<<1, 1>>>();
    BENCH_WARMUP_CHECK(hipDeviceSynchronize());
}
}
