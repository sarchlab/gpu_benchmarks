#ifndef GLOBAL_MEMORY_CONCURRENCY_LAYOUT_H
#define GLOBAL_MEMORY_CONCURRENCY_LAYOUT_H

#include <algorithm>
#include <cstdint>

constexpr uint32_t threads_per_group = 256;
constexpr uint32_t wave_size = 64;
constexpr uint32_t words_per_status_line = 32;
constexpr uint32_t waves_per_group = threads_per_group / wave_size;
constexpr uint32_t payload_sizes[] = {65536, 131072, 262144, 524288, 1048576, 1500160,
                                      2097152, 3000320, 4194304, 8388608, 16777216,
                                      25165824, 33554432, 41943040, 50331648, 58720256, 67108864, 75497472, 83886080,
                                      92274688, 100663296, 109051904, 117440512, 125829120, 134217728};
constexpr uint32_t untouched = 0xffffffff;

inline uint32_t pattern(uint32_t index) { return index ^ 0x5a5a5a5a; }

struct Geometry {
    uint32_t words;
    uint32_t groups;
    uint32_t first_limit;
    uint32_t step_words;

    uint32_t active_groups() const {
        return std::min(groups, (first_limit + threads_per_group - 1) / threads_per_group);
    }
};

inline Geometry geometry(uint32_t bytes, uint32_t fixed_groups)
{
    const uint32_t words = bytes / sizeof(uint32_t);
    if (fixed_groups != 0) {
        return {words, fixed_groups, words, fixed_groups * threads_per_group};
    }
    // Five field planes. Their pitch includes a full wave, so no wave crosses
    // a field boundary. At non-CFD sizes the fifth plane can be shorter.
    const uint32_t pitch = ((words + 5 * wave_size - 1) / (5 * wave_size)) * wave_size;
    return {words, (pitch + threads_per_group - 1) / threads_per_group, pitch, pitch};
}
#endif
