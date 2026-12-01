#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace paired_chase {

constexpr uint32_t distance = 128;

// Use spare regions so that changing the seed also changes the pages sampled.
inline uint64_t region_count(uint32_t pairs)
{
    return pairs + (uint64_t(pairs) + 1) / 2;
}

inline bool valid_geometry(uint32_t pairs, uint32_t boundary, uint32_t laps)
{
    return pairs && laps && boundary >= 4096 && (boundary & (boundary - 1)) == 0 &&
           region_count(pairs) <= (uint64_t(1) << 32) / (2ull * boundary) &&
           uint64_t(laps) <= (UINT32_MAX - 1) / (2ull * pairs);
}

inline uintptr_t alignment_padding(uintptr_t address, uint64_t alignment)
{
    return (-address) & (alignment - 1);
}

// Return byte offsets in *visit* order. Both layouts draw identical regions
// and page-half choices for a given seed. Each region spans two candidate pages.
inline std::vector<uint32_t> make_order(uint32_t pairs, uint32_t boundary,
                                        bool cross, uint32_t seed)
{
    std::vector<uint32_t> regions(region_count(pairs));
    std::iota(regions.begin(), regions.end(), 0u);
    std::mt19937 rng(seed);
    std::shuffle(regions.begin(), regions.end(), rng);
    std::vector<uint32_t> offsets;
    offsets.reserve(2 * pairs);
    for (uint32_t i = 0; i < pairs; ++i) {
        uint64_t region = uint64_t(regions[i]) * 2 * boundary;
        uint64_t half_boundary = boundary / 2 + (rng() & 1u) * uint64_t(boundary);
        uint32_t b = static_cast<uint32_t>(region + (cross ? boundary : half_boundary));
        offsets.push_back(b - distance);
        offsets.push_back(b);
    }
    return offsets;
}

}  // namespace paired_chase
