#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

struct Case {
    int size;
    std::string operation;
    int output_size() const {
        if (operation=="reduce") return 1;
        if (operation=="histogram_even") return 256;
        return size;
    }
    std::string tsv() const { return std::to_string(size)+"\t"+operation; }
};

inline Case lookup(const std::string& line) {
    static const Case cases[] = {
#include "cases.inc"
    };
    for (const auto& c : cases) if (c.tsv() == line) return c;
    throw std::runtime_error("configuration outside the rocPRIM manifest");
}

inline Case single_case() {
    const char* size = std::getenv("BENCH_PARAM_size");
    const char* operation = std::getenv("BENCH_PARAM_operation");
    return lookup(std::string(size ? size : "1024") + "\t" + (operation ? operation : "reduce"));
}

// Use all bits of the same index hash used for the BLAS input generator.
inline std::vector<uint32_t> generate(const Case& c) {
    std::vector<uint32_t> data(c.size);
    for (int i=0; i<c.size; ++i) {
        uint32_t x = i+1;
        x = (x ^ (x >> 16)) * 0x7feb352du;
        x = (x ^ (x >> 15)) * 0x846ca68bu;
        x ^= x >> 16;
        data[i] = c.operation=="histogram_even" ? x & 255u : x;
    }
    return data;
}

inline std::vector<uint32_t> reference(const Case& c, const std::vector<uint32_t>& data) {
    std::vector<uint32_t> out(c.output_size());
    if (c.operation=="reduce")
        out[0] = std::accumulate(data.begin(), data.end(), uint32_t(0));
    else if (c.operation=="inclusive_scan")
        std::partial_sum(data.begin(), data.end(), out.begin());
    else if (c.operation=="radix_sort_keys") {
        out = data;
        std::sort(out.begin(), out.end());
    } else if (c.operation=="histogram_even") {
        for (const auto x : data) ++out.at(x);
    } else {
        throw std::runtime_error("unknown device algorithm");
    }
    return out;
}
