#include "../../common_hip/bench_timing.h"
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include "rmsnorm.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#define HIP(call) BENCH_TIMING_CHECK(call)

struct Case {
    int rows, hidden;
    std::string dtype, mode;

    std::string tsv() const {
        std::ostringstream row;
        row << rows << '\t' << hidden << '\t' << dtype << '\t' << mode;
        return row.str();
    }

    std::string json() const {
        std::ostringstream out;
        out << R"("rows":)" << rows << R"(,"hidden":)" << hidden
            << R"(,"dtype":")" << dtype << R"(","mode":")" << mode << '"';
        return out.str();
    }
};

static const Case& lookup(const std::string& line) {
    static const Case cases[] = {
#include "cases.inc"
    };
    for (const auto& c : cases)
        if (c.tsv() == line) return c;
    throw std::runtime_error("configuration not in aiter_rmsnorm manifest");
}

static Case single_case() {
    auto param = [](const char* key, const char* fallback) {
        const char* value = std::getenv(key);
        return value ? value : fallback;
    };
    std::ostringstream row;
    row << param("BENCH_PARAM_rows", "1") << '\t' << param("BENCH_PARAM_hidden", "4096")
        << '\t' << param("BENCH_PARAM_dtype", "fp16") << '\t' << param("BENCH_PARAM_mode", "plain");
    return lookup(row.str());
}

// Same integer hash as hipblaslt_gemm. Inputs and the residual sum are
// multiples of 1/16 and exactly representable in both storage formats.
static float value(uint32_t i, uint32_t seed) {
    uint32_t x = i + seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    return (int(x % 17) - 8) / 16.0f;
}

template<class T>
struct Buffer {
    T* ptr = nullptr;
    size_t count;
    explicit Buffer(size_t n) : count(n) {
        if (count) HIP(hipMalloc(&ptr, count * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) HIP(hipFree(ptr)); }

    void fill(int seed, float offset = 0) {
        std::vector<T> data(count);
        for (size_t i = 0; i < count; ++i) data[i] = T(offset + value(i, seed));
        HIP(hipMemcpy(ptr, data.data(), count*sizeof(T), hipMemcpyHostToDevice));
    }

    void clear() {
        if (count) HIP(hipMemset(ptr, 0, count * sizeof(T)));
    }
};

constexpr float epsilon = 1e-5f;

template<class T>
static void verify(const Case& c, const T* out, const T* added) {
    const int n = c.hidden;
    std::vector<T> result(n), residual(n);
    std::vector<float> z(n);
    const float tol = c.dtype == "fp16" ? 0.002f : 0.01f;
    for (int r = 0; r < c.rows; ++r) {
        if (n*c.rows > 4096 && r != 0 && r != c.rows/2 && r != c.rows-1) continue;
        HIP(hipMemcpy(result.data(), out+r*n, n*sizeof(T), hipMemcpyDeviceToHost));
        if (added) HIP(hipMemcpy(residual.data(), added+r*n, n*sizeof(T), hipMemcpyDeviceToHost));
        double sum = 0;
        for (int j = 0; j < n; ++j) {
            z[j] = value(r*n+j, 1) + (added ? value(r*n+j, 3) : 0);
            sum += z[j]*z[j];
        }
        const float inv = 1.0 / std::sqrt(sum/n + epsilon);
        for (int j = 0; j < n; ++j) {
            const float expected = z[j]*inv*(1+value(j, 2));
            if (!(std::abs(float(result[j])-expected) <= tol*(1+std::abs(expected))) ||
                (added && float(residual[j]) != z[j]))
                throw std::runtime_error("verification failed at row " + std::to_string(r) +
                                         ", column " + std::to_string(j));
        }
    }
}

template<class Storage, class Scalar>
static void run(const Case& c, int repeats, bool sweep, bench_timer_t* timer) {
    const int n = c.rows*c.hidden;
    const bool add = c.mode == "add";
    Buffer<Storage> input(n), weight(c.hidden), residual(add ? n : 0), out(n), added(add ? n : 0);
    input.fill(1);
    weight.fill(2, 1);
    if (add) residual.fill(3);
    const bool warm = bench_vector_add_warmup(!sweep);
    for (int i = 0; i < repeats; ++i) {
        out.clear();
        added.clear();
        HIP(hipDeviceSynchronize());
        if (warm) bench_warmer_run();
        bench_lap_begin(timer, nullptr);
        aiter::launch_norm<Scalar>(out.ptr, input.ptr, weight.ptr, residual.ptr, added.ptr,
                                   epsilon, c.rows, c.hidden, c.hidden, 0, 0, nullptr);
        HIP(hipGetLastError());
        const bench_lap_t lap = bench_lap_end(timer, nullptr);
        if (bench_cpu_verify()) verify(c, out.ptr, added.ptr);
        std::cout << R"({"type":"kernel","name":"aiter_rmsnorm","iter":)" << i
                  << R"(,"time_ms":)" << lap.gpu_ms << R"(,"host_time_ms":)" << lap.host_ms
                  << R"(,"params":{)" << c.json() << R"(,"vector_add_warmup":)" << (warm?"true":"false")
                  << R"(,"verification":")" << bench_verification_label(n<=4096?"full":"sampled")
                  << "\"}}" << std::endl;
        if (!sweep)
            std::cout << R"({"type":"summary","total_time_ms":)" << lap.gpu_ms << "}" << std::endl;
    }
}

int main(int argc, char** argv) try {
    std::vector<Case> plan;
    int repeats = 1;
    const bool sweep = argc != 1;
    if (!sweep) plan.push_back(single_case());
    else {
        if (argc != 5 || std::string(argv[1]) != "--sweep" || std::string(argv[3]) != "--repeats")
            throw std::runtime_error("expected --sweep cases.tsv --repeats 7");
        repeats = std::stoi(argv[4]);
        if (repeats < 1 || std::to_string(repeats) != argv[4]) throw std::runtime_error("invalid repeats");
        std::ifstream in(argv[2]);
        std::string line;
        if (!std::getline(in, line) || line != "rows\thidden\tdtype\tmode")
            throw std::runtime_error("missing TSV header");
        while (std::getline(in, line)) plan.push_back(lookup(line));
        if (plan.empty() || !in.eof()) throw std::runtime_error("empty or unreadable sweep");
    }
    bench_timer_t timer;
    bench_timer_create(&timer);
    for (const auto& c : plan) {
        if (c.dtype == "fp16") run<__half, aiter::fp16_t>(c, repeats, sweep, &timer);
        else run<hip_bfloat16, aiter::bf16_t>(c, repeats, sweep, &timer);
    }
    bench_timer_destroy(&timer);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "aiter_rmsnorm: " << e.what() << '\n';
    return 1;
}
