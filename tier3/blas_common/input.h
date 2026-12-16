#pragma once

#include <cstdint>

// Integer multiples of 1/16 in [-0.5,0.5] are exact even in E4M3 FNUZ.
inline float value(uint32_t i, uint32_t seed) {
    uint32_t x = i + seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    return (int(x % 17) - 8) / 16.0f;
}
