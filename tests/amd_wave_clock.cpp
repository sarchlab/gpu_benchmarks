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
    struct Launch { uint64_t id; size_t waves; };
    LogBlock<Launch> block{5, 0, {}};
    assert(!block.ready(0));
    assert(block.append({1, 3}) == 0);
    assert(block.fits(2) && !block.fits(3));
    assert(block.append({7, 2}) == 3);
    rejects([&]{ block.append({8, 1}); });
    assert(!block.ready(2) && block.ready(7));
    assert(block_waves(1) > 1 && block_waves(copy_waves + 1) == copy_waves + 1);
    rejects([&]{ block_waves(budget / sizeof(Pair) + 1); });

    Pair logs[] = {{400, 412}, {411, 414}, {399, 405}, {120, 120}, {120, 121}};
    Pair staging[5];
    auto read = [&](size_t window) {
        size_t copies = 0, emissions = 0;
        block.read(staging, window, [&](size_t first, size_t count) {
            assert(first == copies++ * window && first + count <= 5);
            std::copy_n(logs + first, count, staging);
        }, [&](const Launch &launch, Pair span) {
            ++emissions;
            if (launch.id == 1) assert((span.end - span.begin) * tick_ns == 150);
            else assert(span.begin == 120 && span.end == 121);
        });
        assert(emissions == 2 && copies == (5+window-1)/window);
    };
    read(5); // two launches, one copy
    read(2); // split a launch and share a transfer across launch boundaries
    rejects([&]{ read(0); });
    logs[1] = {};
    rejects([&]{ read(2); });
    logs[1] = {30, 29};
    rejects([&]{ read(5); });
}
