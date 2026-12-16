#include "../tier3/aiter_common/attention_ref.h"
#include <cassert>

using namespace attention;

int main() {
    // The first query can only see token zero, regardless of later tokens.
    for (int kv : {1, 8}) {
        Shape prefill{33, 1, kv, false};
        for (int h = 0; h < heads; ++h) {
            auto out = prefill.reference(0, 0, h);
            for (int d = 0; d < dim; ++d)
                assert(out[d] == value((kv == 1 ? 0 : h)*dim+d, 3));
        }
    }

    Shape decode{17, 4, 1, true};
    assert(decode.physical(2, 0) == 6 && decode.physical(2, 1) == 2);
    assert(decode.cache_index(0, 16, 8, true) == 128);
    assert(decode.cache_index(0, 16, 8, false) == 64);
    for (int batch : {1, 4}) {
        for (int tokens : {1, 16, 17, 513, 2048}) {
            Shape s{tokens, batch, 1, true};
            for (bool key : {false, true}) {
                std::vector<bool> used(s.kv_elements());
                for (int b=0; b<batch; ++b)
                    for (int t=0; t<s.pages()*page; ++t)
                        for (int d=0; d<dim; ++d) {
                            int i = s.cache_index(b,t,d,key);
                            assert(i >= 0 && i < s.kv_elements() && !used[i]);
                            used[i] = true;
                        }
            }
        }
    }
}
