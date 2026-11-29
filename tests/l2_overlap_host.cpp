#include "../tier1/l2_overlap/hip/layout.h"
#include <cassert>
#include <set>
#include <vector>
using namespace overlap;

int main() {
    for (unsigned k : k_values) {
        for (bool shifted : {false, true}) {
            Layout l{k, shifted ? 7u : 0u, shifted ? 3u : 1u};
            for (bool control : {false, true}) {
                std::vector<uint32_t> data(blocks * l.region_words());
                for (unsigned i = 0; i < data.size(); ++i) data[i] = payload(i);
                uint32_t sums[blocks]{};
                for (unsigned b = 0; b < blocks; ++b) {
                    unsigned hot = l.hot(b), store = hot + l.store(control);
                    assert(hot % line_words == 0 && l.store(control) > 1);
                    assert(store / line_words == hot / line_words + unsigned(control));
                    std::set<unsigned> lines{hot / line_words, hot / line_words + 1};
                    uint32_t per_round = data.at(hot) + data.at(hot + 1);
                    for (unsigned i = 0; i < k; ++i) {
                        unsigned address = hot + l.independent(i);
                        assert(address < (b+1) * l.region_words());
                        assert(lines.insert(address / line_words).second);
                        per_round += data.at(address);
                    }
                    for (unsigned r = 1; r <= rounds; ++r) {
                        data.at(store) = r;
                        sums[b] += per_round;
                    }
                    assert(sums[b] != 0 && data.at(store) != payload(store));
                }
                assert(verify(l, control, data.data(), sums));
                sums[0] -= payload(l.hot(0)); // omit one hot read
                assert(!verify(l, control, data.data(), sums));
                sums[0] += payload(l.hot(0));
                unsigned target = l.hot(0) + l.store(control);
                data[target] = rounds - 1; // earlier store survived
                assert(!verify(l, control, data.data(), sums));
                data[target] = rounds;
                ++data[l.hot(0) + l.store(!control)]; // store hit both layouts
                assert(!verify(l, control, data.data(), sums));
            }
        }
    }
}
