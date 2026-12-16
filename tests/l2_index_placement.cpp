#include "../tier1/l2_index_placement/hip/placement.h"

#include <cassert>
#include <set>

int main() {
    namespace p = placement;
    size_t cases = 0;
    for (auto n : p::counts) {
        assert(n == (cases < 100 ? 56 + cases / 4 : 96 + (cases - 100) * 4));
        for (std::string layout : {"tile", "tile_shifted"}) {
            auto nodes = probe::offsets(n, "xor", layout);
            assert(nodes.size() == 32 * n);
            assert(std::set<uint32_t>(nodes.begin(), nodes.end()).size() == nodes.size());
            for (size_t k = 0; k < nodes.size(); ++k) {
                size_t i = k % n, j = k / n;
                assert(nodes[k] == (layout == "tile_shifted" ? 131072 : 0)
                                   + 4096 * (64 * i + i / 2) + 128 * j);
                assert(nodes[k] + 4 <= p::window);
            }
            cases += 2;
        }
    }
    assert(cases == 112);
    for (size_t start = 0; start < p::window; start += 4096) {
        auto va = p::target(start);
        assert(va % p::window == 0);
        for (size_t i = 0; i < p::slots; ++i) {
            auto mapping = va - i * p::page;
            assert(start <= mapping && mapping + p::backing <= start + p::reserve);
            assert(mapping <= va && va + p::window <= mapping + p::backing);
        }
    }
    p::Scores scores;
    for (auto &s : scores) s = {300, 301, 302};
    assert(!p::choose(scores).separated());
    scores[2] = {400, 280, 281};
    scores[5] = {326, 350, 0};
    auto choice = p::choose(scores);
    assert(choice.fast == 2 && choice.slow == 5 && choice.gap == 45 && choice.separated());
    scores[5][0] = 325;
    assert(!p::choose(scores).separated());
}
