#include "../tier3/aiter_common/routing_quant_ref.h"

#include <cassert>
#include <algorithm>
#include <numeric>
#include <vector>

// Decode the complete positive FNUZ range and search it for the closest value.
static double decode(int code) {
    const int exponent = code / 8;
    if (!exponent) return std::ldexp(double(code), -10);
    return std::ldexp(1.0 + (code%8)/8.0, exponent-8);
}

int main() {
    for (int x=-17; x<=17; ++x) {
        const double target = std::abs(x)*240.0/17;
        int closest = 0;
        for (int i=1; i<128; ++i)
            if (std::abs(target-decode(i)) < std::abs(target-decode(closest))) closest = i;
        assert(reference::quantized(x, true) == (closest | (x<0 ? 128 : 0)));
        assert(reference::quantized(x, false) == uint8_t(int(x*127.0/17)));
    }
    for (int r=0; r<2048; ++r) {
        for (int n : {8, 64}) {
            auto route = reference::route(r,n);
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            auto score = [&](int i) { return reference::logit(r,i,n); };
            std::sort(order.begin(), order.end(), [&](int a, int b) { return score(a)>score(b); });
            for (int k=0; k<2; ++k) {
                assert(order[k] == route.ids[k]);
                const double expected = std::exp(double(score(order[k]))) /
                    (std::exp(double(score(order[0]))) + std::exp(double(score(order[1]))));
                assert(std::abs(expected-route.weights[k]) < 1e-12);
            }
        }
        int maximum = 0;
        for (int j=0; j<1024; ++j)
            maximum = std::max(maximum, std::abs(reference::level(r,j)));
        assert(maximum == 17);
    }
}
