#pragma once

#include <cstddef>
#include <cstdint>

// Addresses and final contents of the strided_store kernel, shared by the host
// program and its GPU-free test.

constexpr uint32_t wave_size = 64;
constexpr uint32_t store_bytes = sizeof(uint32_t);
constexpr uint32_t line_bytes = 128;  // gfx942 vector-memory cache line
constexpr uint32_t fill_word = 0xffffffffu;
constexpr uint32_t max_small_stride = 256;

inline bool supported_stride(uint64_t stride)
{
    return (stride <= max_small_stride && stride % store_bytes == 0) ||
           stride == 1024 || stride == 2048 || stride == 4096 ||
           stride == 16384 || stride == 524288;
}

struct StoreLayout {
    uint32_t stride;  // bytes between consecutive lanes; zero broadcasts
    uint32_t waves;
    bool private_waves;

    // Bytes from a wave's first stored byte to just past its last.
    uint32_t span() const { return (wave_size - 1) * stride + store_bytes; }

    // Bytes between the regions of consecutive waves. Shared waves overlap
    // completely. Private regions are a whole number of lines apart, so no two
    // waves touch the same line and every wave has the same lane-to-line map.
    uint32_t pitch() const
    {
        return private_waves ? (span() + line_bytes - 1) / line_bytes * line_bytes : 0;
    }

    uint32_t offset(uint32_t wave, uint32_t lane) const { return wave * pitch() + lane * stride; }

    size_t bytes() const { return size_t(waves - 1) * pitch() + span(); }

    // Small-stride allocations are filled and checked in full. At the larger
    // strides the host touches only the stored dwords, as strided_access does.
    bool checks_every_word() const { return stride <= max_small_stride; }
};

// Round r (from zero) stores this value in every wave.
inline uint32_t stored_value(uint32_t lane, uint32_t round) { return (lane << 16) + round; }

// Whether `value` can remain at the address of `lane` after `writes` rounds.
// At stride zero the 64 lanes of every store race on one dword; any of them
// may win, but only with the value of the last round.
inline bool final_value_ok(const StoreLayout &layout, uint32_t lane, uint32_t writes, uint32_t value)
{
    if (layout.stride == 0)
        return (value >> 16) < wave_size && (value & 0xffff) == writes - 1;
    return value == stored_value(lane, writes - 1);
}

// Checks a complete readback of bytes()/4 dwords: every stored dword holds an
// admissible final value and every other dword still holds fill_word. Returns
// the index of the first wrong dword, or -1.
inline ptrdiff_t first_wrong_word(const StoreLayout &layout, uint32_t writes, const uint32_t *words)
{
    const size_t count = layout.bytes() / store_bytes;
    for (size_t i = 0; i < count; ++i) {
        // Position within the owning wave's region. Shared waves have one region.
        const size_t byte = i * store_bytes;
        const size_t in_region = layout.private_waves ? byte % layout.pitch() : byte;
        const bool stored = in_region < layout.span() &&
                            (layout.stride == 0 || in_region % layout.stride == 0);
        const uint32_t lane = layout.stride ? uint32_t(in_region / layout.stride) : 0;
        if (stored ? !final_value_ok(layout, lane, writes, words[i]) : words[i] != fill_word)
            return ptrdiff_t(i);
    }
    return -1;
}
