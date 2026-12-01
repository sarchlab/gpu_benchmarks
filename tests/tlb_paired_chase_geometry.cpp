#include "../tier1/tlb_paired_chase/hip/paired_chain.h"

#include <cassert>
#include <set>
#include <unordered_map>

int main()
{
    using namespace paired_chase;
    assert(!valid_geometry(0, 4096, 8));
    assert(!valid_geometry(3, 6000, 8));
    assert(!valid_geometry(3, 4096, 0));
    assert(!valid_geometry(UINT32_MAX, UINT32_MAX, UINT32_MAX));
    assert(!valid_geometry(1024, 2u << 20, 8));
    assert(!valid_geometry(1, 4096, UINT32_MAX));
    for (uint32_t p = 4096; p <= 2u << 20; p *= 2) {
        const uint64_t alignment = 2ull * p;
        for (uintptr_t raw : {uintptr_t(0), uintptr_t(128), uintptr_t(0x12ab0000)}) {
            uintptr_t pad = alignment_padding(raw, alignment);
            assert(pad < alignment && (raw + pad) % alignment == 0);
        }
        std::set<std::set<uint32_t>> sampled_regions;
        for (uint32_t seed : {42u, 137u, 271u}) {
            for (uint32_t n : {1u, 17u, 512u}) {
                assert(valid_geometry(n, p, 128));
                auto within = make_order(n, p, false, seed);
                auto cross = make_order(n, p, true, seed);
                assert(within.size() == 2 * n && within.size() == cross.size());
                std::set<uint32_t> regions;
                for (uint32_t i = 0; i < 2 * n; i += 2) {
                    assert(within[i] / alignment == cross[i] / alignment);
                    assert(regions.insert(cross[i] / alignment).second);
                    assert(cross[i + 1] % alignment == p);
                    assert(within[i + 1] % p == p / 2);
                }
                if (n == 17) sampled_regions.insert(regions);
                for (const auto *order : {&within, &cross}) {
                    std::set<uint32_t> pages;
                    std::unordered_map<uint32_t, uint32_t> links;
                    for (size_t i = 0; i < 2 * n; ++i) {
                        uint32_t node = order->at(i);
                        assert(node % 4 == 0 && node < region_count(n) * alignment);
                        pages.insert(node / p);
                        assert(links.emplace(node, order->at((i + 1) % (2 * n))).second);
                        if (i % 2 == 0) assert(order->at(i + 1) - node == distance);
                    }
                    assert(pages.size() == (order == &within ? n : 2 * n));
                    uint32_t node = order->front();
                    for (size_t i = 0; i < order->size(); ++i) {
                        assert(node == order->at(i));
                        node = links.at(node);
                    }
                    assert(node == order->front() && links.at(node) != node);
                }
            }
        }
        assert(sampled_regions.size() == 3);
    }
}
