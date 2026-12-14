#pragma once

#include "../blas_common/input.h"
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Case {
    int size;
    std::string operation;
    int kernel_size;
    std::string solver;
    uint64_t preferred_id() const {
        if (bn()) return 0;
        if (solver == "direct") return 85;
        return dims()==3 ? 138 : 137;
    }

    bool bn() const { return operation == "batchnorm"; }
    int dims() const { return operation == "conv3d" ? 3 : 2; }
    int channels() const { return dims() == 3 ? 4 : 16; }
    int outputs() const { return dims() == 3 ? 8 : 16; }
    int spatial(int n) const { return n*n*(dims()==3 ? n : 1); }
    const char* api() const {
        return bn() ? "miopenBatchNormalizationForwardInference" : "miopenConvolutionForwardImmediate";
    }
    std::string tsv() const {
        return std::to_string(size) + "\t" + operation + "\t" + std::to_string(kernel_size) + "\t" + solver;
    }
    std::string json() const {
        std::ostringstream out;
        out << R"("size":)" << size << R"(,"operation":")" << operation
            << R"(","kernel_size":)" << kernel_size << R"(,"solver":")" << solver << "\"";
        return out.str();
    }
};

inline const Case cases[] = {
#include "cases.inc"
};

inline Case lookup(const std::string& line) {
    for (const auto& c : cases) if (c.tsv() == line) return c;
    throw std::runtime_error("configuration outside the miopen manifest");
}

inline Case single_case() {
    auto param = [](const char* name, const char* fallback) {
        const char* v = std::getenv(name);
        return v ? v : fallback;
    };
    const std::string operation = param("BENCH_PARAM_operation", "conv2d");
    return lookup(std::string(param("BENCH_PARAM_size", "8")) + "\t" +
                  operation + "\t" +
                  param("BENCH_PARAM_kernel_size", operation=="batchnorm" ? "0" : "3") + "\t" +
                  param("BENCH_PARAM_solver", operation=="batchnorm" ? "native" : "direct"));
}

constexpr double epsilon = 1e-5;

inline double batchnorm(int channel, float x) {
    const double scale = 1 + value(channel, 3), bias = value(channel, 4);
    const double mean = value(channel, 5), variance = 1 + value(channel, 6);
    return scale * (x-mean) / std::sqrt(variance+epsilon) + bias;
}

// Cross-correlation in NCHW or NCDHW order. The depth of a 2D tensor is one.
inline std::vector<double> reference(const Case& c, const std::vector<float>& x,
                                     const std::vector<float>& w) {
    const int n = c.size, plane = c.spatial(n);
    std::vector<double> y(c.outputs()*plane);
    if (c.bn()) {
        for (int i=0; i<int(y.size()); ++i) y[i] = batchnorm(i/plane, x[i]);
        return y;
    }
    const int k = c.kernel_size, pad = k/2;
    const int depth = c.dims()==3 ? n : 1, kd = c.dims()==3 ? k : 1;
    for (int oc=0; oc<c.outputs(); ++oc)
        for (int ic=0; ic<c.channels(); ++ic)
            for (int f=0; f<c.spatial(k); ++f) {
                const float weight = w[(oc*c.channels()+ic)*c.spatial(k) + f];
                const int dz = f/(k*k)-kd/2, dy = f/k%k-pad, dx = f%k-pad;
                for (int z=0; z<depth; ++z) {
                    if (z+dz < 0 || z+dz >= depth) continue;
                    for (int r=0; r<n; ++r) {
                        if (r+dy < 0 || r+dy >= n) continue;
                        const int base = (z*n+r)*n;
                        for (int j=0; j<n; ++j) {
                            if (j+dx < 0 || j+dx >= n) continue;
                            y[oc*plane+base+j] += weight * x[ic*plane+base+j+dz*n*n+dy*n+dx];
                        }
                    }
                }
            }
    return y;
}
