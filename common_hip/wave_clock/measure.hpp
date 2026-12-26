#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <limits>

namespace wave_clock {

inline void require(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

constexpr uint64_t frequency = 100000000;  // CDNA3 and CDNA4 wall clock
constexpr uint64_t tick_ns = 1000000000 / frequency;
constexpr uint64_t budget = 2ull << 30;

struct Pair {
    uint64_t begin, end;
};

struct Trailer {
    uint64_t output;
    uint32_t groups_x, groups_xy, waves_per_group, local_x, local_xy, padding;
};

static_assert(sizeof(Pair) == 16 && sizeof(Trailer) == 32);

template <typename Dispatch>
size_t layout(const Dispatch &p, Trailer *trailer) {
    uint64_t groups = 1, threads = 1;
    auto multiply = [&](uint32_t dim, uint32_t size) {
        require(dim && size && dim % size == 0, "non-uniform grid");
        threads *= size;
        groups *= dim / size;
        require(threads <= 1024 && groups <= budget / sizeof(Pair),
                "invalid or excessive grid");
    };
    multiply(p.grid_size_x, p.workgroup_size_x);
    trailer->groups_x = groups;
    trailer->local_x = threads;
    multiply(p.grid_size_y, p.workgroup_size_y);
    trailer->groups_xy = groups;
    trailer->local_xy = threads;
    multiply(p.grid_size_z, p.workgroup_size_z);
    trailer->waves_per_group = (threads + 63) / 64;
    size_t waves = groups * trailer->waves_per_group;
    require(waves <= budget / sizeof(Pair), "dispatch exceeds wave scratch budget");
    return waves;
}

inline Pair measure(const Pair *log, size_t waves) {
    Pair span{std::numeric_limits<uint64_t>::max(), 0};
    for (size_t i = 0; i < waves; ++i) {
        auto value = log[i];
        require(value.begin && value.end >= value.begin, "missing/invalid wave record");
        span.begin = std::min(span.begin, value.begin);
        span.end = std::max(span.end, value.end);
    }
    require(span.end > span.begin && span.end <= std::numeric_limits<uint64_t>::max()/tick_ns,
            "invalid hardware clock interval");
    return span;
}
}  // namespace wave_clock
