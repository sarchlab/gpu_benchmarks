#pragma once

#include "../blas_common/input.h"
#include <cmath>
#include <complex>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Case {
    int size, rank, batch_count;
    int volume() const {
        int points = 1;
        for (int d=0; d<rank; ++d) points *= size;
        return points;
    }
    std::string tsv() const {
        return std::to_string(size)+"\t"+std::to_string(rank)+"\t"+std::to_string(batch_count);
    }
    std::string json() const {
        std::ostringstream out;
        out << R"("size":)" << size << R"(,"rank":)" << rank << R"(,"batch_count":)" << batch_count;
        return out.str();
    }
};

inline Case lookup(const std::string& line) {
    static const Case cases[] = {
#include "cases.inc"
    };
    for (const auto& c : cases) if (c.tsv() == line) return c;
    throw std::runtime_error("configuration outside the rocFFT manifest");
}

inline Case single_case() {
    auto param = [](const char* name, const char* fallback) {
        const char* v = std::getenv(name);
        return std::string(v ? v : fallback);
    };
    return lookup(param("BENCH_PARAM_size","32") + "\t" + param("BENCH_PARAM_rank","1") +
                  "\t" + param("BENCH_PARAM_batch_count","1"));
}

using Complex = std::complex<double>;

// A CPU radix-2 transform on each axis. The first axis is contiguous.
inline std::vector<Complex> reference(const Case& c) {
    const int n = c.size, count = c.volume()*c.batch_count;
    std::vector<Complex> result(count);
    for (int i=0; i<count; ++i) result[i] = {value(i,1),value(i,2)};
    std::vector<Complex> roots(n/2);
    for (int j=0; j<n/2; ++j) roots[j] = std::polar(1.0, -2*std::acos(-1.0)*j/n);
    int stride = 1;
    for (int d=0; d<c.rank; ++d) {
        for (int block=0; block<count; block+=n*stride)
            for (int start=block; start<block+stride; ++start) {
                for (int i=1, rev=0; i<n; ++i) {
                    int bit = n/2;
                    for (; rev&bit; bit>>=1) rev ^= bit;
                    rev ^= bit;
                    if (i < rev) std::swap(result[start+i*stride], result[start+rev*stride]);
                }
                for (int len=2; len<=n; len*=2)
                    for (int k=0; k<n; k+=len)
                        for (int j=0; j<len/2; ++j) {
                            const int a = start+(k+j)*stride, b = a+len/2*stride;
                            const Complex t = roots[j*(n/len)] * result[b];
                            result[b] = result[a]-t;
                            result[a] += t;
                        }
            }
        stride *= n;
    }
    return result;
}
