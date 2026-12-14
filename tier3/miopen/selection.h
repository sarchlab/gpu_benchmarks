#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct Solution {
    std::string algorithm;
    uint64_t id;
    size_t workspace;
};

using Catalog = std::map<int, std::vector<Solution>>;

// Inspect all sizes in a series even for a partial sweep. Prefer a common
// family, then a common ID within that family, preserving MIOpen's order
// among remaining choices at each size.
inline Solution select_solution(const Catalog& series, int size) {
    const auto& offered = series.at(size);
    auto covers = [&](auto match) {
        return std::all_of(series.begin(), series.end(), [&](const auto& item) {
            return std::any_of(item.second.begin(), item.second.end(), match);
        });
    };
    for (bool common : {true, false}) {
        for (const char* family : {"direct", "implicit_gemm", "gemm", "winograd", "fft"}) {
            auto belongs = [&](const Solution& s) { return s.algorithm == family; };
            if (common && !covers(belongs)) continue;
            auto first = std::find_if(offered.begin(), offered.end(), belongs);
            if (first == offered.end()) continue;
            for (const auto& candidate : offered) {
                if (belongs(candidate) && covers([&](const Solution& s) {
                    return belongs(s) && s.id == candidate.id;
                })) return candidate;
            }
            return *first;
        }
    }
    throw std::runtime_error("no supported MIOpen convolution solution");
}
