// Address-pattern predictions under contiguous 8 MiB-aligned physical memory.
#include "../tier1/l2_index_probe/hip/ring.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <set>

int main() {
    for (std::string layout : {"single", "tile", "tile_shifted"}) {
        for (std::string pattern : {"modulo", "xor", "spread"}) {
            for (unsigned n = 1; n <= 24; ++n) {
                const auto nodes = probe::offsets(n, pattern, layout);
                assert(nodes.size() == n * (layout == "single" ? 1 : 32));
                assert(nodes.front() == (layout == "tile_shifted" ? 131072 : 0));
                assert(std::set<uint32_t>(nodes.begin(), nodes.end()).size() == nodes.size());
                std::array<unsigned, 16 * 128> modulo{}, folded{};
                for (auto address : nodes) {
                    assert(address % 128 == 0 && address < probe::bytes);
                    unsigned slice = (address / 128) % 16;
                    unsigned q = address / 2048;
                    ++modulo[slice * 128 + (q % 128)];
                    unsigned index = 0;
                    for (; q; q >>= 7) index ^= q % 128;
                    ++folded[slice * 128 + index];
                }
                unsigned other = layout == "single" || pattern == "spread" ? 1 : std::min(n, 2u);
                assert(*std::max_element(modulo.begin(), modulo.end()) ==
                       (pattern == "modulo" ? n : other));
                assert(*std::max_element(folded.begin(), folded.end()) ==
                       (pattern == "xor" ? n : other));
            }
        }
    }
}
