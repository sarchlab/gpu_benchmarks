#pragma once

#include "../../common_hip/bench_timing.h"
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace bench {

struct Case {
    int rows, extent;
    std::string dtype;
};

inline Case lookup(const std::string& line) {
    static const Case cases[] = {
#include "cases.inc"
    };
    for (const auto& c : cases) {
        if (std::to_string(c.rows) + "\t" + std::to_string(c.extent) + "\t" + c.dtype == line)
            return c;
    }
    throw std::runtime_error("configuration outside the workload manifest");
}

inline std::string param(const std::string& name, const char* fallback) {
    const char* v = std::getenv(("BENCH_PARAM_" + name).c_str());
    return v ? v : fallback;
}

// Same index hash as aiter_rmsnorm with seed 1 and four times the amplitude.
inline float value(uint32_t i) {
    uint32_t x = i + 1;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    return (int(x % 17) - 8) / 4.0f;
}

template<class T>
struct Buffer {
    T* ptr = nullptr;
    size_t count;
    explicit Buffer(size_t n) : count(n) {
        BENCH_TIMING_CHECK(hipMalloc(&ptr, n * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { BENCH_TIMING_CHECK(hipFree(ptr)); }

    template<class Init>
    void fill(Init init) {
        std::vector<T> data(count);
        for (size_t i = 0; i < count; ++i) data[i] = T(init(i));
        BENCH_TIMING_CHECK(hipMemcpy(ptr, data.data(), count*sizeof(T), hipMemcpyHostToDevice));
    }
};

template<class T>
std::vector<T> download(const T* ptr, size_t count) {
    std::vector<T> result(count);
    BENCH_TIMING_CHECK(hipMemcpy(result.data(), ptr, count*sizeof(T), hipMemcpyDeviceToHost));
    return result;
}

template<class T, class Reference>
void verify(const Case& c, const T* output, int columns, Reference reference) {
    const float tolerance = c.dtype == "fp16" ? 0.002f : 0.01f;
    std::vector<T> row(columns);
    for (int i = 0; i < c.rows; ++i) {
        if (columns*c.rows > 4096 && i != 0 && i != c.rows/2 && i != c.rows-1) continue;
        BENCH_TIMING_CHECK(hipMemcpy(row.data(), output+i*columns, columns*sizeof(T),
                                    hipMemcpyDeviceToHost));
        for (int j = 0; j < columns; ++j) {
            float expected = reference(i, j);
            if (!(std::abs(float(row[j])-expected) <= tolerance*(1+std::abs(expected))))
                throw std::runtime_error("verification failed at row " + std::to_string(i) +
                                         ", column " + std::to_string(j));
        }
    }
}

template<class Workload>
void run(const char* name, const std::string& axis, const Case& c, int repetitions,
         bool sweep, bench_timer_t* timer) {
    Workload op(c);
    const bool warm = bench_vector_add_warmup(!sweep);
    // Workloads with a second output verify both tensors in full.
    constexpr bool paired = requires { op.clear(); op.verify(); };
    const char* coverage = "full";
    if constexpr (!paired)
        if (op.output.count > 4096) coverage = "sampled";
    for (int i = 0; i < repetitions; ++i) {
        if constexpr (paired)
            op.clear();
        else
            BENCH_TIMING_CHECK(hipMemset(op.output.ptr, 0, op.output.count*sizeof(*op.output.ptr)));
        BENCH_TIMING_CHECK(hipDeviceSynchronize());
        if (warm) bench_warmer_run();
        bench_lap_begin(timer, nullptr);
        op.launch();
        BENCH_TIMING_CHECK(hipGetLastError());
        auto lap = bench_lap_end(timer, nullptr);
        if (bench_cpu_verify()) {
            if constexpr (paired)
                op.verify();
            else
                verify(c, op.output.ptr, op.columns, [&](int r, int j){ return op.reference(r, j); });
        }
        std::cout << R"({"type":"kernel","name":")" << name << R"(","iter":)" << i
                  << R"(,"time_ms":)" << lap.gpu_ms << R"(,"host_time_ms":)" << lap.host_ms
                  << R"(,"params":{"rows":)" << c.rows << ",\"" << axis << "\":" << c.extent
                  << R"(,"dtype":")" << c.dtype << R"(","vector_add_warmup":)" << (warm?"true":"false")
                  << R"(,"verification":")" << bench_verification_label(coverage)
                  << "\"}}" << std::endl;
        if (!sweep)
            std::cout << R"({"type":"summary","total_time_ms":)" << lap.gpu_ms << "}" << std::endl;
    }
}

template<template<class> class Workload>
int execute(int argc, char** argv, const char* name, const std::string& axis, const char* default_extent,
            const char* default_dtype = "fp16") try {
    std::vector<Case> plan;
    int repeats = 1;
    const bool sweep = argc != 1;
    if (!sweep) {
        plan.push_back(lookup(param("rows", "1") + "\t" + param(axis, default_extent) +
                              "\t" + param("dtype", default_dtype)));
    } else {
        if (argc != 5 || std::string(argv[1]) != "--sweep" || std::string(argv[3]) != "--repeats")
            throw std::runtime_error("expected --sweep cases.tsv --repeats 7");
        repeats = std::stoi(argv[4]);
        if (repeats < 1 || std::to_string(repeats) != argv[4]) throw std::runtime_error("invalid repeats");
        std::ifstream in(argv[2]);
        std::string line;
        if (!std::getline(in, line) || line != "rows\t"+axis+"\tdtype")
            throw std::runtime_error("missing TSV header");
        while (std::getline(in, line)) plan.push_back(lookup(line));
        if (plan.empty() || !in.eof()) throw std::runtime_error("empty or unreadable sweep");
    }
    bench_timer_t timer;
    bench_timer_create(&timer);
    for (const auto& c : plan) {
        if (c.dtype == "fp16") run<Workload<__half>>(name, axis, c, repeats, sweep, &timer);
        else run<Workload<hip_bfloat16>>(name, axis, c, repeats, sweep, &timer);
    }
    bench_timer_destroy(&timer);
    return 0;
} catch (const std::exception& e) {
    std::cerr << name << ": " << e.what() << '\n';
    return 1;
}

} // namespace bench
