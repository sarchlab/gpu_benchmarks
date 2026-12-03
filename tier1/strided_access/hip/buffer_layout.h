#pragma once

#include <cstdint>

// gfx942 buffer-resource descriptor, MI300 ISA sections 9.1.5 and 9.1.8.
struct alignas(16) BufferDescriptor {
    uint32_t base_lo;
    uint32_t base_hi_stride_flags;
    uint32_t num_records;
    uint32_t format_index_stride;
};
static_assert(sizeof(BufferDescriptor) == 16, "The GPU expects four SGPRs");

struct BufferLayout {
    uint32_t record_stride;
    uint32_t lane_index_step;
    bool address_swizzle;

    // Preserve the logical byte stride even beyond the 14-bit SRD stride field.
    // Every supported large stride is a power of two. For broadcast, use index 0.
    static BufferLayout from_stride(uint32_t stride, bool swizzle) {
        if (stride == 0) return {4, 0, swizzle};
        uint32_t step = 1;
        while (stride / step > 0x3fff) step *= 2;
        return {stride / step, step, swizzle};
    }

    uint32_t byte_offset(uint32_t lane) const {
        const uint32_t index = lane * lane_index_step;
        if (!address_swizzle) return index * record_stride;
        // First dword of each record, 64 indices per swizzle group.
        return (index / 64) * 64 * record_stride + (index % 64) * 4;
    }

    BufferDescriptor descriptor(uintptr_t base, bool cache_swizzle) const {
        const uint32_t flags = (uint32_t(cache_swizzle) << 30) |
                               (uint32_t(address_swizzle) << 31);
        // 32-bit data format, index-stride encoding 3 = 64, ADD_TID_ENABLE = 0.
        return {uint32_t(base), uint32_t((base >> 32) & 0xffff) | (record_stride << 16) | flags,
                63 * lane_index_step + 1, (3u << 21) | (4u << 15)};
    }
};
