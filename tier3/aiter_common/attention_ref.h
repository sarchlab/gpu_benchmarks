#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace attention {

constexpr int heads = 8, dim = 128, page = 16;

// The same hash as hipblaslt_gemm, scaled to multiples of 1/8 in [-1,1].
inline float value(uint32_t i, uint32_t seed) {
    uint32_t x = i + seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    return (int(x % 17) - 8) / 8.0f;
}

struct Shape {
    int tokens, batch, kv_heads;
    bool paged;

    int queries() const { return paged ? 1 : tokens; }
    int pages() const { return (tokens + page - 1) / page; }
    int q_elements() const { return batch * queries() * heads * dim; }
    int kv_elements() const {
        return batch * (paged ? pages()*page : tokens) * kv_heads * dim;
    }

    // Reverse the page order and interleave sequences in physical storage.
    int physical(int b, int p) const { return (pages()-1-p)*batch + b; }

    // BF16 K: [block, dim/8, page, 8]. V: [block, page/8, dim, 8].
    int cache_index(int b, int t, int d, bool is_key) const {
        const int base = physical(b, t/page) * page*dim;
        const int slot = t%page;
        if (is_key) return base + (d/8*page + slot)*8 + d%8;
        return base + (slot/8*dim + d)*8 + slot%8;
    }

    // Logical token-major coordinates. This oracle never reads the packed caches.
    std::vector<double> reference(int b, int row, int h) const {
        const int length = paged ? tokens : row+1;
        const int qbase = ((b*queries()+row)*heads+h)*dim;
        const int kh = h / (heads / kv_heads);
        std::vector<double> scores(length), output(dim);
        for (int t=0; t<length; ++t) {
            const int kbase = ((b*tokens+t)*kv_heads+kh)*dim;
            double dot = 0;
            for (int d=0; d<dim; ++d)
                dot += value(qbase+d, 1) * value(kbase+d, 2);
            scores[t] = dot / std::sqrt(double(dim));
        }
        const double maximum = *std::max_element(scores.begin(), scores.end());
        double sum = 0;
        for (int t=0; t<length; ++t) {
            const double weight = std::exp(scores[t]-maximum);
            sum += weight;
            const int vbase = ((b*tokens+t)*kv_heads+kh)*dim;
            for (int d=0; d<dim; ++d) output[d] += weight * value(vbase+d, 3);
        }
        for (double& v : output) v /= sum;
        return output;
    }
};

} // namespace attention
