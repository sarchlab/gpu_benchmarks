#pragma once
#include "../../l2_index_probe/hip/ring.h"

#include <algorithm>
#include <array>
#include <cstddef>

namespace placement {
constexpr uint32_t counts[] = {
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
    72, 73, 74, 75, 76, 77, 78, 79, 80, 96, 112, 128
};
constexpr uint32_t steps = 65537;
constexpr uint32_t scout_steps = 32769;
constexpr size_t page = 2u << 20;
constexpr size_t window = 64u << 20;
constexpr size_t backing = 2 * window;
constexpr size_t slots = window / page;
constexpr size_t reserve = backing + 2 * window;

// Slide the whole handle under the same aligned VA. No partial handle mapping.
inline uintptr_t target(uintptr_t start) {
    return ((start + window - 1) & ~(window - 1)) + window;
}

struct Choice {
    size_t fast, slow;
    double gap;
    bool separated() const { return gap >= 45; }
};

using Scores = std::array<std::array<double, 3>, slots>;
inline Choice choose(Scores scores) {
    std::array<double, slots> medians;
    for (size_t i = 0; i < slots; ++i) {
        std::sort(scores[i].begin(), scores[i].end());
        medians[i] = scores[i][1];
    }
    auto first = medians.begin(), last = medians.end();
    auto lo = std::min_element(first, last);
    auto hi = std::max_element(first, last);
    return {size_t(lo - first), size_t(hi - first), *hi - *lo};
}
}  // namespace placement
