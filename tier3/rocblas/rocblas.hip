#include "../../common_hip/bench_timing.h"
#include <rocblas/rocblas.h>
#include "cases.h"
#include <fstream>
#include <iostream>
#include <type_traits>

// Same sweep boundaries as hipBLASLt. Markers and warmers are outside the call.
extern "C" __global__ void lt_begin() {}
extern "C" __global__ void lt_end() {}

static void check(rocblas_status status, const char* api) {
    if (status != rocblas_status_success)
        throw std::runtime_error(std::string(api) + " failed, status " + std::to_string(int(status)));
}

template<class T>
struct Buffer {
    T* ptr = nullptr;
    size_t bytes;
    explicit Buffer(size_t count) : bytes(count*sizeof(T)) {
        BENCH_TIMING_CHECK(hipMalloc(&ptr, bytes));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { BENCH_TIMING_CHECK(hipFree(ptr)); }

    std::vector<T> fill(int seed) {
        std::vector<T> data(bytes/sizeof(T));
        for (size_t i=0; i<data.size(); ++i) data[i] = value(i, seed);
        BENCH_TIMING_CHECK(hipMemcpy(ptr, data.data(), bytes, hipMemcpyHostToDevice));
        return data;
    }

    void describe(const char* name) const {
        std::cout << ",\"" << name << "\":\"0x" << std::hex << uintptr_t(ptr)
                  << std::dec << "\",\"" << name << "_bytes\":" << bytes;
    }
};

template<class T>
static void launch(rocblas_handle handle, const Case& c, const T* a, const T* b, T* d) {
    const T alpha = 1, beta = 0;
    const int n = c.size;
    const auto op = c.transpose.back() == 'N' ? rocblas_operation_none : rocblas_operation_transpose;
    if constexpr (std::is_same_v<T, double>) {
        check(rocblas_dgemm(handle, rocblas_operation_none, op,
                            n, n, n, &alpha, a, n, b, n, &beta, d, n), c.api());
    } else if (c.batch_count == 1) {
        check(rocblas_sgemv(handle, op, n, n, &alpha, a, n, b, 1, &beta, d, 1), c.api());
    } else {
        check(rocblas_sgemv_strided_batched(handle, op, n, n, &alpha, a, n, n*n,
                                             b, 1, n, &beta, d, 1, n, c.batch_count), c.api());
    }
}

template<class T>
static void run(rocblas_handle handle, bench_timer_t& timer, const Buffer<uint8_t>& work,
                const Case& c, int repeats, bool sweep) {
    const int n = c.size;
    const int count = c.batch_count*n*(c.gemv() ? 1 : n);
    Buffer<T> a(c.batch_count*n*n), b(count), d(count);
    const auto left = a.fill(1), right = b.fill(2);
    const bool verify = bench_cpu_verify(), warm = bench_vector_add_warmup(!sweep);
    const auto expected = verify ? reference(c, left, right) : std::vector<T>();
    std::vector<T> actual(count);
    if (sweep) {
        std::cout << R"({"type":"info",)" << c.json();
        a.describe("a"); b.describe("b"); d.describe("d"); work.describe("workspace");
        std::cout << "}" << std::endl;
    }
    for (int i=0; i<repeats; ++i) {
        BENCH_TIMING_CHECK(hipMemset(d.ptr, 0, d.bytes));
        BENCH_TIMING_CHECK(hipDeviceSynchronize());
        if (warm) bench_warmer_run();
        if (sweep) {
            // Ensure rocprofv3 records the marker's end before the first BLAS dispatch.
            lt_begin<<<1,1>>>();
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
        }
        bench_lap_begin(&timer, nullptr);
        launch(handle, c, a.ptr, b.ptr, d.ptr);
        auto lap = bench_lap_end(&timer, nullptr);
        if (sweep) {
            lt_end<<<1,1>>>();
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
        }
        if (verify) {
            BENCH_TIMING_CHECK(hipMemcpy(actual.data(), d.ptr, d.bytes, hipMemcpyDeviceToHost));
            if (actual != expected) throw std::runtime_error("CPU verification failed for " + c.tsv());
        }
        std::cout << R"({"type":"kernel","name":")" << c.api() << R"(","iter":)" << i
                  << R"(,"time_ms":)" << lap.gpu_ms << R"(,"host_time_ms":)" << lap.host_ms
                  << R"(,"params":{)" << c.json() << R"(,"vector_add_warmup":)" << (warm?"true":"false")
                  << R"(,"verification":")" << bench_verification_label("full") << "\"}}" << std::endl;
        if (!sweep)
            std::cout << R"({"type":"summary","total_time_ms":)" << lap.gpu_ms << "}" << std::endl;
    }
}

int main(int argc, char** argv) try {
    const bool sweep = argc != 1;
    int repeats = 1;
    std::vector<Case> plan;
    if (!sweep) plan.push_back(single_case());
    else {
        if (argc != 5 || std::string(argv[1]) != "--sweep" || std::string(argv[3]) != "--repeats")
            throw std::runtime_error("expected --sweep cases.tsv --repeats 7");
        repeats = std::stoi(argv[4]);
        if (repeats < 1 || std::to_string(repeats) != argv[4]) throw std::runtime_error("invalid repeats");
        std::ifstream in(argv[2]);
        std::string line;
        if (!std::getline(in,line) || line != "size\toperation\ttranspose\tbatch_count")
            throw std::runtime_error("missing TSV header");
        while (std::getline(in,line)) plan.push_back(lookup(line));
        if (plan.empty() || !in.eof()) throw std::runtime_error("empty or unreadable sweep");
    }
    Buffer<uint8_t> workspace(32u<<20);
    rocblas_handle handle;
    check(rocblas_create_handle(&handle), "rocblas_create_handle");
    check(rocblas_set_workspace(handle, workspace.ptr, workspace.bytes), "rocblas_set_workspace");
    bench_timer_t timer;
    bench_timer_create(&timer);
    for (const auto& c : plan) {
        if (c.gemv()) run<float>(handle, timer, workspace, c, repeats, sweep);
        else run<double>(handle, timer, workspace, c, repeats, sweep);
    }
    bench_timer_destroy(&timer);
    check(rocblas_destroy_handle(handle), "rocblas_destroy_handle");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
