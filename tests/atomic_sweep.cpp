#include "../tier1/atomic_operations/hip/atomic_sweep.h"
#include <cassert>

using namespace atomic_bench;

int main() {
    // Two workgroups of two threads, two updates per thread. The production
    // manifest uses 256 threads; these small fixtures exercise the same mapping.
    Problem p;
    p.blocks = 2;
    p.block = 2;
    p.ops = 2;
    Sweep s{p, "grouped", 4, 2, false, true};
    assert(verify_sweep(s, {4,4}, {1,2,5,4}));
    assert(!verify_sweep(s, {4,4}, {1,2,4,5}));
    s.p.operation = "atomicCAS";
    assert(verify_sweep(s, {2,3}, {1,2,1,1}));
    assert(!verify_sweep(s, {2,3}, {1,1,2,1}));
    assert(!verify_sweep(s, {3,3}, {3,2,0,1}));
    s.p.operation = "atomicMin";
    assert(verify_sweep(s, {0,0}, {UINT32_MAX,0,0,UINT32_MAX}));
    assert(!verify_sweep(s, {0,0}, {0,0,0,0}));
    s = {p, "strided", 16, 1, false, false};
    std::vector<uint32_t> data(13);
    for (unsigned i = 0; i < 13; i += 4) data[i] = 2;
    assert(s.words() == 13 && verify_sweep(s, data, {}));
    data[9] = 1;
    assert(!verify_sweep(s, data, {}));
    s = {p, "private", 4, 1, false, true};
    assert(verify_sweep(s, {2,2,2,2}, {1,1,1,1}));
    assert(!verify_sweep(s, {2,2,2,2}, {1,1,1}));
    s = {p, "shared", 0, 1, true, true};
    assert(verify_sweep(s, {0x41000000}, {1,5,9,13}));  // 8.0f
    s.p.blocks = 4096;
    s.p.block = 256;
    s.p.ops = 512;
    // 2^29 increments: stop at 2^24 and retain the sum modulo 2^32.
    assert(verify_word(s, 0x4b800000, 0xff800000));
    assert(!verify_word(s, 0x4e000000, 0xff800000));
    assert(!verify_word(s, 0x4b800000, 0));
    return 0;
}
