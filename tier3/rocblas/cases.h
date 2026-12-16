#pragma once

#include "../blas_common/input.h"
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Case {
    int size;
    std::string operation, transpose;
    int batch_count;

    bool gemv() const { return operation == "sgemv"; }
    const char* api() const {
        if (!gemv()) return "rocblas_dgemm";
        return batch_count == 1 ? "rocblas_sgemv" : "rocblas_sgemv_strided_batched";
    }

    std::string tsv() const {
        std::ostringstream out;
        out << size << '\t' << operation << '\t' << transpose << '\t' << batch_count;
        return out.str();
    }

    std::string json() const {
        std::ostringstream out;
        out << R"("size":)" << size << R"(,"operation":")" << operation
            << R"(","transpose":")" << transpose << R"(","batch_count":)" << batch_count;
        return out.str();
    }
};

inline Case lookup(const std::string& line) {
    static const Case cases[] = {
#include "cases.inc"
    };
    for (const auto& c : cases) if (c.tsv() == line) return c;
    throw std::runtime_error("configuration outside the rocblas manifest");
}

inline Case single_case() {
    auto param = [](const char* name, const char* fallback) {
        const char* v = std::getenv(name);
        return v ? v : fallback;
    };
    std::ostringstream row;
    row << param("BENCH_PARAM_size", "64") << '\t'
        << param("BENCH_PARAM_operation", "sgemv") << '\t'
        << param("BENCH_PARAM_transpose", "N") << '\t'
        << param("BENCH_PARAM_batch_count", "1");
    return lookup(row.str());
}

// All inputs are multiples of 1/16. Even 2048 products fit exactly in FP32.
template<class T>
std::vector<T> reference(const Case& c, const std::vector<T>& a, const std::vector<T>& b) {
    const int n = c.size, columns = c.gemv() ? 1 : n;
    std::vector<T> expected(n*columns*c.batch_count);
    for (int batch=0; batch<c.batch_count; ++batch) {
        const int matrix = batch*n*n, output = batch*n*columns;
        for (int j=0; j<columns; ++j)
            for (int k=0; k<n; ++k) {
                const T v = b[output + (c.transpose == "NT" ? j+k*n : k+j*n)];
                for (int i=0; i<n; ++i)
                    expected[output + i+j*n] += v * a[matrix + (c.transpose == "T" ? k+i*n : i+k*n)];
            }
    }
    return expected;
}
