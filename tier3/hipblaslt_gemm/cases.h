#pragma once

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

struct Shape { int m, n, k; };

struct Case {
    int size;
    std::string shape, dtype, transpose, epilogue;
    int batch_count;

    Shape dimensions() const {
        if (shape == "square") return {size, size, size};
        if (shape == "tall_skinny") return {size, 256, 256};
        if (shape == "short_wide") return {256, size, 256};
        if (shape == "large_k") return {256, 256, size};
        if (shape == "projection") return {size, 4096, 4096};
        if (shape == "qkv") return {size, 12288, 4096};
        if (shape == "ffn_up") return {size, 11008, 4096};
        if (shape == "ffn_down") return {size, 4096, 11008};
        if (shape == "qk") return {size, size, 128};
        if (shape == "pv") return {size, 128, size};
        throw std::runtime_error("unknown shape");
    }

    auto key() const {
        return std::tie(size, shape, dtype, transpose, epilogue, batch_count);
    }

    std::string tsv() const {
        std::ostringstream out;
        out << size << '\t' << shape << '\t' << dtype << '\t' << transpose
            << '\t' << epilogue << '\t' << batch_count;
        return out.str();
    }

    std::string json() const {
        auto [m, n, k] = dimensions();
        std::ostringstream out;
        out << R"("size":)" << size << R"(,"shape":")" << shape
            << R"(","dtype":")" << dtype << R"(","transpose":")" << transpose
            << R"(","epilogue":")" << epilogue << R"(","batch_count":)" << batch_count
            << R"(,"m":)" << m << R"(,"n":)" << n << R"(,"k":)" << k;
        return out.str();
    }
};

inline const Case cases[] = {
#include "cases.inc"
};

inline Case lookup(const std::string& row) {
    for (const Case& c : cases) if (c.tsv() == row) return c;
    throw std::runtime_error("configuration not in hipblaslt_gemm manifest");
}

inline Case single_case() {
    auto param = [](const char* name, const char* fallback) {
        auto value = std::getenv(name);
        return value ? value : fallback;
    };
    std::ostringstream row;
    row << param("BENCH_PARAM_size", "64") << '\t'
        << param("BENCH_PARAM_shape", "square") << '\t'
        << param("BENCH_PARAM_dtype", "fp16") << '\t'
        << param("BENCH_PARAM_transpose", "NN") << '\t'
        << param("BENCH_PARAM_epilogue", "none") << '\t'
        << param("BENCH_PARAM_batch_count", "1");
    return lookup(row.str());
}

// Integer multiples of 1/16 in [-0.5,0.5] are exact even in E4M3 FNUZ.
inline float value(uint32_t i, uint32_t seed) {
    uint32_t x = i + seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    return (int(x % 17) - 8) / 16.0f;
}

inline float reference(const Case& c, int batch, int row, int col) {
    auto [m, n, k] = c.dimensions();
    float acc = 0;
    for (int i = 0; i < k; ++i) {
        int a = batch*m*k + (c.transpose[0] == 'N' ? row*k+i : i*m+row);
        int b = batch*k*n + (c.transpose[1] == 'N' ? i*n+col : col*k+i);
        acc += value(a, 1) * value(b, 2);
    }
    if (c.epilogue != "none") acc += value(col, 3);
    if (c.epilogue == "bias_gelu")
        acc *= 0.5f * (1.0f + std::tanh(0.79788456f * acc * (1 + 0.044715f*acc*acc)));
    return acc;
}
