#include "../tier1/strided_store_arbitration/hip/layout.h"

#include <cassert>
#include <set>

static void check_addresses(const Layout &layout) {
    std::set<unsigned> addresses;
    for (unsigned wave = 0; wave < layout.waves; ++wave) {
        unsigned phase_index = layout.placement == Placement::one_group ? wave : wave / 8;
        unsigned base = wave * 131072 + (layout.phase * phase_index % 8) * 128;
        for (unsigned lane = 0; lane < 64; ++lane) {
            unsigned address = layout.address(wave, lane);
            assert(address == base + lane * layout.stride);
            assert(address / 131072 == wave);
            assert(addresses.insert(address).second);
        }
    }
}

int main() {
    for (unsigned stride : {128u, 256u, 1024u}) {
        for (unsigned waves : {8u, 16u})
            for (unsigned phase : {0u, 1u, 2u, 4u})
                check_addresses({Placement::one_group, waves, stride, phase});
        for (auto placement : {Placement::two_groups_one_cu, Placement::two_groups_two_cus})
            for (unsigned phase : {0u, 1u, 2u})
                check_addresses({placement, 16, stride, phase});
    }
    Layout split{Placement::two_groups_two_cus, 16, 128, 1};
    WaveRecord r[16]{};
    for (unsigned i = 0; i < 16; ++i) {
        r[i].begin = 5;
        r[i].end = 105;
        // Separate SEs; share the CU ID on each SE.
        r[i].hw_id = (i >= 8 ? 1u << 13 : 0) | i;
    }
    assert(observed_placement(split, r));
    assert(all_wave_overlap(r, 16) == 1);
    r[15].begin = 35; r[15].end = 135;
    assert(all_wave_overlap(r, 16) == .70);
    r[15].begin = 200; r[15].end = 300;
    assert(all_wave_overlap(r, 16) == 0);
    for (unsigned i = 8; i < 16; ++i) r[i].xcc_id = 1;
    assert(!observed_placement(split, r));
    for (unsigned i = 8; i < 16; ++i) {
        r[i].xcc_id = 0;
        r[i].hw_id = i;
    }
    assert(!observed_placement(split, r));
    split.placement = Placement::two_groups_one_cu;
    assert(observed_placement(split, r));
    r[14].hw_id = 1u << 12; // SH/SA also identifies a CU.
    assert(!observed_placement(split, r));
}
