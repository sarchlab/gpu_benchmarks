#pragma once
#include <cstdint>

namespace overlap {
constexpr unsigned line_words = 128 / sizeof(uint32_t);
constexpr unsigned blocks = 4;
constexpr unsigned threads = 64;
constexpr unsigned rounds = 1021;
constexpr unsigned k_values[] = {0, 1, 4, 8, 16, 32, 64};

struct Layout {
    unsigned k;
    unsigned base_lines;
    unsigned stride_lines;

    unsigned independent(unsigned i) const { return (2 + i * stride_lines) * line_words; }
    unsigned region_words() const { return (base_lines + 2 + k * stride_lines) * line_words; }
    unsigned hot(unsigned block) const { return block * region_words() + base_lines * line_words; }
    unsigned store(bool control) const { return 2 + (control ? line_words : 0); }
};

inline uint32_t payload(unsigned index) {
    uint32_t x = index + 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    return x ^ (x >> 13);
}

inline uint32_t expected_sum(const Layout &layout, unsigned block) {
    const unsigned hot = layout.hot(block);
    uint32_t sum = payload(hot) + payload(hot + 1);
    for (unsigned i = 0; i < layout.k; ++i)
        sum += payload(hot + layout.independent(i));
    return rounds * sum;
}

inline bool verify(const Layout &layout, bool control, const uint32_t *data,
                   const uint32_t *sums) {
    for (unsigned b = 0; b < blocks; ++b) {
        if (sums[b] != expected_sum(layout, b)) return false;
        const unsigned target = layout.hot(b) + layout.store(control);
        for (unsigned j = b * layout.region_words(); j < (b + 1) * layout.region_words(); ++j) {
            const uint32_t expected = j == target ? rounds : payload(j);
            if (data[j] != expected) return false;
        }
    }
    return true;
}
} // namespace overlap
