#include "constants.hpp"
#include "images.hpp"
#include <cstddef>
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

Pair encoded(uint64_t begin, uint64_t end, uint32_t stamp) {
    return {begin ^ (uint64_t{stamp} << 32), end};
}

void test_stamps() {
    static_assert(offsetof(Trailer, stamp) == 28);
    const uint32_t last = launch_stamp(1, stamp_count-1);
    const uint32_t next = launch_stamp(2, stamp_count-1);
    assert(last == 0xfffff000 && next == 0x1000);
    assert(launch_stamp(stamp_count, 0) == last);
    rejects([]{ launch_stamp(0, 0); });
    rejects([]{ launch_stamp(stamp_count+1, 0); });
    // A wave can cross a stamp boundary. Never truncate its raw ticks.
    const auto pair = encoded(wave_limit-1, wave_limit+1, last);
    assert(decode_pair(pair, last).begin == wave_limit-1);
    assert(decode_pair({5, 6}, 0).begin == 5); // simulator replay
    rejects([&]{ decode_pair(pair, next); });
    rejects([&]{ decode_pair({5, 6}, next); });
    rejects([&]{ decode_pair(encoded(0, 6, next), next); });
    rejects([&]{ decode_pair(encoded(10, 9, next), next); });
    assert(decode_pair(encoded(10, wave_limit+9, next), next).begin == 10);
    rejects([&]{ decode_pair(encoded(10, wave_limit+10, next), next); });
}

int main() {
    test_images();
    test_stamps();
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
    struct Launch { uint64_t id; size_t waves; uint32_t stamp; };
    const uint32_t a = launch_stamp(1, 42), b = launch_stamp(7, 42);
    LogBlock<Launch> block{5, 0, {}};
    assert(!block.ready(0));
    assert(block.append({1, 3, a}) == 0);
    assert(block.fits(2) && !block.fits(3));
    assert(block.append({7, 2, b}) == 3);
    rejects([&]{ block.append({8, 1, launch_stamp(8, 42)}); });
    assert(!block.ready(2) && block.ready(7));
    assert(block_waves(1) > 1 && block_waves(copy_waves + 1) == copy_waves + 1);
    rejects([&]{ block_waves(budget / sizeof(Pair) + 1); });

    Pair logs[] = {encoded(400, 412, a), encoded(411, 414, a), encoded(399, 405, a),
                   encoded(120, 120, b), encoded(120, 121, b)};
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
    logs[1] = encoded(411, 414, b); // one stale slot among valid waves
    rejects([&]{ read(5); });
}
