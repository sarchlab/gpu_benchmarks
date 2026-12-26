#include "measure.hpp"
#include <cassert>

using namespace wave_clock;

struct Grid {
    uint32_t grid_size_x, grid_size_y, grid_size_z;
    uint16_t workgroup_size_x, workgroup_size_y, workgroup_size_z;
};

template<typename F>
void rejects(F f) {
    try { f(); }
    catch (const std::runtime_error &) { return; }
    assert(false);
}

int main() {
    Trailer t{};
    assert(layout(Grid{64, 64, 1, 16, 16, 1}, &t) == 64);
    assert(t.groups_x == 4 && t.groups_xy == 16 && t.waves_per_group == 4);
    assert(layout(Grid{130, 2, 2, 65, 1, 1}, &t) == 16);
    assert(layout(Grid{1u << 31, 1, 1, 256, 1, 1}, &t) == 33554432);
    rejects([&]{ layout(Grid{64, 2, 2, 0, 1, 1}, &t); });
    rejects([&]{ layout(Grid{63, 2, 2, 8, 1, 1}, &t); });
    rejects([&]{ layout(Grid{1u << 31, 64, 1, 256, 1, 1}, &t); });
    Pair logs[] = {{400, 412}, {411, 414}, {399, 405}};
    auto span = measure(logs, 3);
    assert((span.end - span.begin) * tick_ns == 150);
    logs[1] = {};
    rejects([&]{ measure(logs, 3); });
    logs[1] = {30, 29};
    rejects([&]{ measure(logs, 3); });
}
