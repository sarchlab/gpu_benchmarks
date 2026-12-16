#include "../tier3/rocprim/cases.h"
#include <cassert>
#include <limits>

int main() {
    static const Case cases[] = {
#include "../tier3/rocprim/cases.inc"
    };
    static_assert(sizeof(cases)/sizeof(Case)==64);
    const auto maximum = std::numeric_limits<uint32_t>::max();
    const std::vector<uint32_t> sample{maximum, 3, 7, 3};
    assert(reference({4,"reduce"},sample) == std::vector<uint32_t>{12});
    assert(reference({4,"inclusive_scan"},sample) == std::vector<uint32_t>({maximum,2,9,12}));
    assert(reference({4,"radix_sort_keys"},sample) == std::vector<uint32_t>({3,3,7,maximum}));
    const auto hist = reference({4,"histogram_even"},{0,255,0,3});
    assert(hist.size()==256 && hist[0]==2 && hist[255]==1 && hist[3]==1);
    for (const auto& c : cases) {
        auto in = generate(c);
        auto out = reference(c,in);
        assert(int(in.size()) == c.size && int(out.size()) == c.output_size());
        if (c.operation=="histogram_even") {
            assert(*std::max_element(in.begin(),in.end()) < 256);
            assert(std::accumulate(out.begin(),out.end(),0) == c.size);
        } else {
            assert(in[0]==0x688990c0u && in[1]==0xd1132181u);
        }
    }
}
