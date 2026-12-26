#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace reference {

// Each row contains all 35 values, hence absmax = 17 * unit. Nonzero
// normalized levels avoid both FP8 ties and subnormals.
inline int level(int row, int col) { return (13*col + 7*row)%35 - 17; }
inline float unit(int row) { return (1 << (row%4)) / 16.0f; }

#ifdef GPUBENCH_GFX950
constexpr int fp8_max = 448, fp8_bias = 7; // OCP E4M3
#else
constexpr int fp8_max = 240, fp8_bias = 8; // E4M3 FNUZ
#endif

inline uint8_t quantized(int x, bool fp8) {
    if (!fp8) return static_cast<uint8_t>(x*127/17); // AITER truncates toward zero.
    if (!x) return 0;
    const double magnitude = std::abs(x)*double(fp8_max)/17;
    const int exponent = std::ilogb(magnitude);
    const int significand = int(std::round(std::ldexp(magnitude, 3-exponent)));
    // A rounded significand of 16 carries.
    return (x < 0 ? 128 : 0) + (exponent+fp8_bias)*8 + significand-8;
}

inline float logit(int row, int expert, int count) {
    // 13 is coprime to either expert count. Each row has a unique ordering.
    return ((13*expert + 7*row)%count - count/2) * (1+row%3) / 16.0f;
}

struct Route {
    std::array<int, 2> ids;
    std::array<double, 2> weights;
};

inline Route route(int row, int count) {
    int first = 0, second = 1;
    auto score = [&](int e) { return logit(row, e, count); };
    if (score(first) < score(second)) std::swap(first, second);
    for (int e=2; e<count; ++e) {
        if (score(e) > score(first)) {
            second = first;
            first = e;
        } else if (score(e) > score(second)) {
            second = e;
        }
    }
    const double ratio = std::exp(double(score(second)-score(first)));
    return {{first, second}, {1/(1+ratio), ratio/(1+ratio)}};
}

} // namespace reference
