#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace probe {
constexpr uint32_t bytes = 8u << 20;

inline std::vector<uint32_t> offsets(uint32_t bases, const std::string &pattern,
                                      const std::string &layout) {
    const bool single = layout == "single";
    const uint32_t shift = layout == "tile_shifted" ? 131072 : 0;
    std::vector<uint32_t> nodes;
    // Touch all sparse bases before moving on to another line of each tile.
    for (uint32_t j = 0; j < (single ? 1u : 32u); ++j) {
        for (uint32_t i = 0; i < bases; ++i) {
            uint32_t low = 0;
            if (pattern == "spread") low = 2 * i;
            if (pattern == "xor") low = single ? i : (i & ~1u);
            nodes.push_back(shift + 2048 * (128 * i + low) + 128 * j);
        }
    }
    return nodes;
}
}
