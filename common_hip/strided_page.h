#pragma once

#include <cstdint>

// Page sweeps always start on a 2 MiB boundary. This controls the virtual
// address pattern; it does not assert a physical translation granularity.
namespace strided_page {
constexpr uint32_t bytes = 2u << 20;
constexpr uint32_t padding = bytes - 1;

inline uint8_t *align(uint8_t *ptr) {
    return reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(ptr) + padding) & ~uintptr_t(padding));
}

inline bool valid_stride(uint64_t stride) {
    return stride >= (192u << 10) && stride <= bytes && stride % 128 == 0;
}

inline uint32_t pitch(uint32_t stride) {
    return (63 * stride + 4 + 127) & ~127u;
}
} // namespace strided_page
