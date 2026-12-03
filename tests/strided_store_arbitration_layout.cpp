#include "../tier1/strided_store_arbitration/hip/layout.h"

#include <cassert>
#include <set>

int main() {
    for (auto placement : {Placement::one_group, Placement::two_groups_one_cu,
                           Placement::two_groups_two_cus}) {
        for (unsigned phase : {0u, 1u, 2u, 4u}) {
            for (unsigned stride : {128u, 256u, 1024u}) {
                Layout l{placement, 16, stride, phase};
                std::set<unsigned> addresses;
                for (unsigned w = 0; w < l.waves; ++w) {
                    unsigned phase_index = placement == Placement::one_group ? w : w / 8;
                    unsigned base = w * 131072 + (phase * phase_index % 8) * 128;
                    for (unsigned lane = 0; lane < 64; ++lane) {
                        unsigned addr = l.address(w, lane);
                        assert(addr == base + lane * stride);
                        assert(addr / 131072 == w);
                        assert(addresses.insert(addr).second);
                    }
                }
            }
        }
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
