#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strided_lines {
inline bool enabled() {
    const char *s = std::getenv("BENCH_PARAM_sweep");
    return s && !std::strcmp(s, "cache_lines");
}

inline bool valid_stride(uint64_t bytes) {
    return bytes >= 128 && bytes <= 256 * 128 && bytes % 128 == 0;
}
} // namespace strided_lines
