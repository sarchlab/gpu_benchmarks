#include "../tier1/global_memory_concurrency/hip/layout.h"

#include <cassert>
#include <iostream>
#include <vector>

int main()
{
    unsigned geometries = 0;
    for (uint32_t bytes : payload_sizes) {
        for (uint32_t fixed : {0u, 8u, 64u, 256u}) {
            ++geometries;
            const Geometry g = geometry(bytes, fixed);
            assert(bytes % (wave_size * sizeof(uint32_t)) == 0);
            assert(g.first_limit % wave_size == 0 && g.step_words % wave_size == 0);
            std::vector<bool> visited(g.words / wave_size, false);
            uint32_t active = 0;
            for (uint32_t group = 0; group < g.groups; ++group) {
                bool used = false;
                for (uint32_t lane_base = 0; lane_base < threads_per_group; lane_base += wave_size) {
                    uint32_t i = group * threads_per_group + lane_base;
                    if (i >= g.first_limit) continue;
                    for (; i < g.words; i += g.step_words) {
                        assert(i + wave_size <= g.words);
                        assert(!visited[i / wave_size]);
                        visited[i / wave_size] = true;
                        used = true;
                    }
                }
                if (used) ++active;
            }
            assert(std::all_of(visited.begin(), visited.end(), [](bool v) { return v; }));
            assert(active == g.active_groups());
            if (!fixed && (bytes == 1500160 || bytes == 3000320)) {
                assert(g.step_words * 5 == g.words);
                assert(g.groups == (bytes == 1500160 ? 293u : 586u));
            }
        }
    }
    std::cout << geometries << " geometries cover every payload wave exactly once\n";
}
