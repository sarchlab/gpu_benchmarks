#pragma once
#include "../hip/atomic_sweep.h"

// Inline PTX fixes the number of global operations per active thread. For
// example, the shared Add must not turn into a single warp-level increment.
enum class NativeOp { Add, FloatAdd, Minimum, CAS };

template<NativeOp Op, bool Return>
__device__ __forceinline__ void atomic_loop(unsigned* data, unsigned* results,
                                           unsigned ops, unsigned stride, unsigned shift) {
    const unsigned index = (blockIdx.x >> shift) * blockDim.x + threadIdx.x;
    unsigned* addr = data + index * (stride / 4);
    unsigned sum = 0;
    for (unsigned i = 0; i < ops; ++i) {
        unsigned old = 0;
        if (Op == NativeOp::Add) {
            if (Return)
                asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(addr) : "memory");
            else
                asm volatile("red.global.add.u32 [%0], 1;" :: "l"(addr) : "memory");
        } else if (Op == NativeOp::FloatAdd) {
            if (Return) {
                float value;
                asm volatile("atom.global.add.f32 %0, [%1], %2;" : "=f"(value) : "l"(addr), "f"(1.0f) : "memory");
                old = unsigned(value);
            } else {
                asm volatile("red.global.add.f32 [%0], %1;" :: "l"(addr), "f"(1.0f) : "memory");
            }
        } else if (Op == NativeOp::Minimum) {
            if (Return)
                asm volatile("atom.global.min.u32 %0, [%1], 0;" : "=r"(old) : "l"(addr) : "memory");
            else
                asm volatile("red.global.min.u32 [%0], 0;" :: "l"(addr) : "memory");
        } else {
            unsigned expected;
            asm volatile("atom.global.add.u32 %0, [%1], 0;" : "=r"(expected) : "l"(addr) : "memory");
            old = atomicCAS(addr, expected, expected + 1u) == expected;
        }
        sum += old;
    }
    if (Return) results[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

#define ATOMIC_KERNEL(name, op, ret) \
extern "C" __global__ void name(unsigned* data, unsigned* results, unsigned ops, unsigned stride, unsigned shift) { \
    atomic_loop<op, ret>(data, results, ops, stride, shift); \
}
ATOMIC_KERNEL(atomic_add_u32, NativeOp::Add, false)
ATOMIC_KERNEL(atomic_add_u32_ret, NativeOp::Add, true)
ATOMIC_KERNEL(atomic_add_f32, NativeOp::FloatAdd, false)
ATOMIC_KERNEL(atomic_add_f32_ret, NativeOp::FloatAdd, true)
ATOMIC_KERNEL(atomic_min_u32, NativeOp::Minimum, false)
ATOMIC_KERNEL(atomic_min_u32_ret, NativeOp::Minimum, true)
ATOMIC_KERNEL(atomic_cas_u32_ret, NativeOp::CAS, true)
#undef ATOMIC_KERNEL

static int run_atomic_sweep(const atomic_bench::Sweep& s) {
    using namespace atomic_bench;
    const auto& p = s.p;
    const std::string symbol = s.kernel();
    auto kernel = cas(p) ? atomic_cas_u32_ret :
        s.minimum() ? (s.returns ? atomic_min_u32_ret : atomic_min_u32) :
        s.fp32 ? (s.returns ? atomic_add_f32_ret : atomic_add_f32) :
        (s.returns ? atomic_add_u32_ret : atomic_add_u32);

    uint32_t* data = nullptr;
    uint32_t* results = nullptr;
    const size_t bytes = s.words() * sizeof(uint32_t);
    const size_t out_bytes = threads(p) * sizeof(uint32_t);
    BENCH_TIMING_CHECK(cudaMalloc(&data, bytes));
    BENCH_TIMING_CHECK(cudaMemset(data, s.minimum() ? 0xff : 0, bytes));
    if (s.returns) {
        BENCH_TIMING_CHECK(cudaMalloc(&results, out_bytes));
        BENCH_TIMING_CHECK(cudaMemset(results, 0xa5, out_bytes));
    }

    char params[1024];
    const int n = std::snprintf(params, sizeof(params),
        "\"ops_per_thread\":%d,\"num_blocks\":%d,\"threads_per_block\":%d,\"atomic_op\":\"%s\","
        "\"datatype\":\"%s\",\"return_value\":\"%s\",\"address_pattern\":\"%s\","
        "\"lane_stride_bytes\":%u,\"sharing_degree\":%u,\"num_threads\":%llu,"
        "\"attempted_operations\":%llu,\"total_atomic_operations\":%llu,"
        "\"initial_counter\":%u,\"workload\":\"atomic_sweep_v1\",\"verification\":\"%s\"",
        p.ops, p.blocks, p.block, p.operation, s.fp32 ? "fp32" : "uint32", s.returns ? "true" : "false",
        s.pattern.c_str(), s.stride, s.sharing, (unsigned long long)threads(p),
        (unsigned long long)attempts(p), (unsigned long long)attempts(p) * (cas(p) ? 2 : 1),
        s.initial(), "per_address_v1");
    if (n < 0 || size_t(n) >= sizeof(params)) throw std::runtime_error("atomic metadata overflow");

    uint32_t ops = p.ops, stride = s.stride, shift = 0;
    while ((1u << shift) < s.sharing) ++shift;
    void* args[] = {&data, &results, &ops, &stride, &shift};
    const double elapsed = bench_run_once(symbol.c_str(), params, [&]() {
        BENCH_TIMING_CHECK(cudaLaunchKernel(reinterpret_cast<const void*>(kernel),
                                            dim3(p.blocks), dim3(p.block), args, 0, nullptr));
    });
    bench_emit_summary(elapsed);

    bool passed = true;
    {
        std::vector<uint32_t> counters(s.words()), values(s.returns ? threads(p) : 0);
        BENCH_TIMING_CHECK(cudaMemcpy(counters.data(), data, bytes, cudaMemcpyDeviceToHost));
        if (s.returns)
            BENCH_TIMING_CHECK(cudaMemcpy(values.data(), results, out_bytes, cudaMemcpyDeviceToHost));
        passed = verify_sweep(s, counters, values);
        std::fprintf(stderr, "%s (%zu counters, %zu thread results)\n",
                     passed ? "PASS" : "FAIL", s.counters(), values.size());
    }
    if (results) BENCH_TIMING_CHECK(cudaFree(results));
    BENCH_TIMING_CHECK(cudaFree(data));
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
