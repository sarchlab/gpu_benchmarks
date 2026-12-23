#include "../common_hip/strided_lines.h"
#include "../tier1/strided_read/hip/buffer_layout.h"

#include <cassert>
#include <vector>

int main() {
    std::vector<unsigned> strides{1024, 2048, 4096, 16384, 524288};
    for (unsigned stride = 0; stride <= 256; stride += 4) strides.push_back(stride);
    for (unsigned invalid : {0u, 4u, 127u, 129u, 32772u, 32896u})
        assert(!strided_lines::valid_stride(invalid));
    for (unsigned stride = 128; stride <= 32768; stride += 128) {
        assert(strided_lines::valid_stride(stride));
        const auto layout = BufferLayout::from_stride(stride, false);
        for (unsigned lane = 0; lane < 64; ++lane)
            assert(layout.byte_offset(lane) == lane * stride);
    }
    constexpr uintptr_t base = 0x123456789000ull;
    for (unsigned stride : strides) {
        for (bool address : {false, true}) {
            const auto layout = BufferLayout::from_stride(stride, address);
            const auto regular = layout.descriptor(base, false);
            const auto swizzled = layout.descriptor(base, true);
            assert(regular.base_lo == uint32_t(base));
            assert((regular.base_hi_stride_flags & 0xffff) == (base >> 32));
            assert((regular.base_hi_stride_flags >> 30) == 2u * address);
            assert((regular.base_hi_stride_flags ^ swizzled.base_hi_stride_flags) == (1u << 30));
            const unsigned record_bytes = (regular.base_hi_stride_flags >> 16) & 0x3fff;
            assert((regular.format_index_stride >> 21 & 3) == 3);
            for (unsigned lane = 0; lane < 64; ++lane) {
                const unsigned index = lane * layout.lane_index_step;
                assert(index < regular.num_records);
                assert(index * record_bytes == lane * stride);
                unsigned expected = lane * stride;
                if (address && stride && stride <= 4096) expected = lane * 4;
                if (address && stride == 16384) expected = (lane / 32) * 524288 + (lane % 32) * 8;
                assert(layout.byte_offset(lane) == expected);
            }
        }
    }
}
