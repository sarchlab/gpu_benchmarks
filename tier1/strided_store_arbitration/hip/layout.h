#pragma once

#include <algorithm>
#include <cstdint>

enum class Placement { one_group, two_groups_one_cu, two_groups_two_cus };

struct Layout {
    Placement placement;
    unsigned waves, stride, phase;

    unsigned groups() const { return placement == Placement::one_group ? 1 : 2; }
    unsigned waves_per_group() const { return waves / groups(); }
    unsigned wave_delta() const { return groups() == 1 ? phase : 0; }
    unsigned group_shift() const { return groups() == 2 ? phase : 0; }
    unsigned bytes() const { return waves * 131072; }

    unsigned address(unsigned wave, unsigned lane) const {
        const unsigned group = wave / waves_per_group();
        return wave * 131072 + (wave * wave_delta() + group * group_shift()) % 8 * 128 + lane * stride;
    }
};

struct WaveRecord {
    uint64_t begin, end;
    uint32_t hw_id, xcc_id, reserved[2];
};
static_assert(sizeof(WaveRecord) == 32, "gfx942 record stride");

// gfx942 HW_ID[14:8] = SE_ID, SH_ID, CU_ID; lower bits include the SIMD
// and wave slot. The same seven bits occur on multiple XCDs.
inline uint32_t cu_on_xcd(uint32_t hw_id) { return (hw_id >> 8) & 0x7f; }
inline bool same_cu(const WaveRecord &a, const WaveRecord &b) {
    return a.xcc_id == b.xcc_id && cu_on_xcd(a.hw_id) == cu_on_xcd(b.hw_id);
}

inline bool observed_placement(const Layout &l, const WaveRecord *r) {
    for (unsigned i = 0; i < l.waves; ++i) {
        const unsigned group_start = i / l.waves_per_group() * l.waves_per_group();
        if (r[i].end <= r[i].begin || !same_cu(r[i], r[group_start])) return false;
    }
    if (l.groups() == 1) return true;
    const auto &second = r[l.waves_per_group()];
    return r[0].xcc_id == second.xcc_id &&
           same_cu(r[0], second) == (l.placement == Placement::two_groups_one_cu);
}

// Conservative concurrency measure: fraction of the shortest wave's loop
// interval during which every wave was between its two clock reads.
inline double all_wave_overlap(const WaveRecord *r, unsigned n) {
    uint64_t latest_begin = r[0].begin, earliest_end = r[0].end;
    uint64_t shortest = r[0].end - r[0].begin;
    for (unsigned i = 1; i < n; ++i) {
        latest_begin = std::max(latest_begin, r[i].begin);
        earliest_end = std::min(earliest_end, r[i].end);
        shortest = std::min(shortest, r[i].end - r[i].begin);
    }
    return earliest_end > latest_begin ? double(earliest_end - latest_begin) / shortest : 0;
}
