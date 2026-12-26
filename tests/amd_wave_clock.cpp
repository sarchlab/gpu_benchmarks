#include "constants.hpp"
#include "images.hpp"
#include <cstdio>
#include <cstring>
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

void test_images() {
    Images images;
    char jit[] = "\177ELF\0jit";
    const std::string original(jit, sizeof(jit));
    images.memory(5, 10, jit, sizeof(jit));
    std::memset(jit, 0, sizeof(jit));
    assert(*images.get(5, 10) == original);
    rejects([&]{ images.memory(5, 11, jit, sizeof(jit)); });
    rejects([&]{ images.memory(5, 11, jit, Images::limit); });
    rejects([&]{ images.memory(5, 10, original.data(), original.size()); });
    rejects([&]{ images.get(6, 10); });
    rejects([&]{ images.get(5, 11); });

    auto file = std::tmpfile();
    const std::string other("\177ELFfile");
    assert(file && std::fwrite(other.data(), 1, other.size(), file) == other.size());
    assert(!std::fflush(file));
    images.file(5, 11, fileno(file));
    assert(std::ftell(file) == static_cast<long>(other.size()));
    assert(!std::fclose(file));
    images.memory(6, 12, original.data(), original.size());
    assert(images.unload(5, []{ return 1; }) == 1);
    assert(*images.get(5, 11) == other);
    auto pending = images.get(5, 10);
    assert(!images.unload(5, []{ return 0; }));
    rejects([&]{ images.get(5, 10); });
    rejects([&]{ images.get(5, 11); });
    assert(*images.get(6, 12) == original);
    images.memory(5, 10, other.data(), other.size());
    assert(*images.get(5, 10) == other && *pending == original);
    assert(images.resident() == original.size()*2 + other.size());
    pending.reset();
    assert(images.resident() == original.size() + other.size());
    assert(!images.unload(5, []{ return 0; }));
    assert(!images.unload(6, []{ return 0; }));
    assert(images.resident() == 0);
}

int main() {
    test_images();
    Constants constants;
    uint64_t first = 0, other = 0;
    size_t copies = 0;
    auto apply = [&](uint64_t &seen) {
        constants.apply(5, 1000, 2000, {{32, 8}}, seen,
            [&](uint64_t to, uint64_t from, size_t length) {
                assert(to == 2032 && from == 1032 && length == 4);
                ++copies;
            });
    };
    constants.written(5, 1032, 4);
    apply(first);
    apply(first);
    constants.forget(6);
    apply(other);
    assert(copies == 2);
    constants.written(5, 1032, 4);
    apply(first);
    assert(copies == 3);
    constants.written(5, 1032, 9);
    rejects([&]{ apply(first); });
    constants.forget(5);
    constants.written(5, 1040, 4);
    rejects([&]{ apply(other); });
    constants.forget(5);
    other = 0;
    apply(other);
    assert(copies == 3);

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
