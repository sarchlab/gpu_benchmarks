#pragma once

#include "atomic_reference.h"
#include <algorithm>
#include <string>

namespace atomic_bench {

// The original CLI is still the single-counter benchmark. The ROCm sweep
// supplies these extra controls together and launches the assembly kernels.
inline bool is_sweep() {
    return std::getenv("BENCH_PARAM_datatype") || std::getenv("BENCH_PARAM_return_value") ||
           std::getenv("BENCH_PARAM_address_pattern") || std::getenv("BENCH_PARAM_lane_stride_bytes") ||
           std::getenv("BENCH_PARAM_sharing_degree");
}

struct Sweep {
    Problem p;
    std::string pattern;
    unsigned stride;  // bytes
    unsigned sharing;
    bool fp32;
    bool returns;

    bool minimum() const { return std::strcmp(p.operation, "atomicMin") == 0; }

    std::string kernel() const {
        if (cas(p)) return "atomic_cas_u32_ret";
        std::string name = minimum() ? "atomic_min_u32" : fp32 ? "atomic_add_f32" : "atomic_add_u32";
        return returns ? name + "_ret" : name;
    }

    size_t counters() const { return stride ? threads(p) / sharing : 1; }
    size_t words() const { return (counters() - 1) * (stride / 4) + 1; }
    uint32_t initial() const { return minimum() ? UINT32_MAX : 0; }
};

inline Sweep sweep_parameters(const Problem& p) {
    auto required = [](const char* key) -> std::string {
        const char* v = std::getenv(key);
        if (!v || !*v) throw std::invalid_argument(std::string("missing ") + key);
        return v;
    };
    const auto type = required("BENCH_PARAM_datatype");
    const auto ret = required("BENCH_PARAM_return_value");
    const auto pattern = required("BENCH_PARAM_address_pattern");
    const auto stride = required("BENCH_PARAM_lane_stride_bytes");
    const auto sharing = required("BENCH_PARAM_sharing_degree");
    if ((p.ops != 8 && p.ops != 64 && p.ops != 512) ||
        (p.blocks != 1 && p.blocks != 512 && p.blocks != 4096) || p.block != 256)
        throw std::invalid_argument("unsupported atomic sweep size or geometry");
    if ((type != "uint32" && type != "fp32") || (ret != "true" && ret != "false") ||
        (type == "fp32" && std::strcmp(p.operation, "atomicAdd")) || (cas(p) && ret != "true"))
        throw std::invalid_argument("invalid atomic operation, datatype or return_value");
    if (!((pattern == "shared" && stride == "0" && sharing == "1") ||
          (pattern == "private" && stride == "4" && sharing == "1") ||
          (pattern == "strided" && (stride == "16" || stride == "64" || stride == "128") && sharing == "1") ||
          (pattern == "grouped" && stride == "4" && p.blocks > 1 &&
           (sharing == "2" || sharing == "8" || sharing == "64"))))
        throw std::invalid_argument("invalid atomic address pattern, stride or sharing degree");
    return {p, pattern, unsigned(std::stoul(stride)), unsigned(std::stoul(sharing)),
            type == "fp32", ret == "true"};
}

// A single word is updated in an unspecified order. For +1, summing old
// values over all its writers cancels the dependence on that order. At
// 2^24 a float stops advancing (nearest-even), but the old value is still
// returned on every subsequent attempt.
inline bool verify_word(const Sweep& s, uint32_t word, uint64_t sum) {
    const uint64_t n = attempts(s.p) / s.counters();
    if (cas(s.p))
        return sum >= unsigned(s.p.ops) && sum <= n && word == sum;
    const uint64_t last = s.fp32 ? std::min<uint64_t>(n, 1u << 24) : n;
    uint32_t expected = s.minimum() ? 0 : uint32_t(last);
    if (s.fp32) {
        float value = float(last);
        std::memcpy(&expected, &value, sizeof(expected));
    }
    const uint32_t checksum = s.minimum() ? UINT32_MAX :
        uint32_t(last * (last - 1) / 2 + (n - last) * last);
    return word == expected && (!s.returns || uint32_t(sum) == checksum);
}

inline bool verify_sweep(const Sweep& s, const std::vector<uint32_t>& data,
                         const std::vector<uint32_t>& results) {
    if (data.size() != s.words() || results.size() != (s.returns ? threads(s.p) : 0)) return false;
    std::vector<uint64_t> sums(s.counters());
    for (size_t tid = 0; tid < results.size(); ++tid) {
        if (cas(s.p) && results[tid] > unsigned(s.p.ops)) return false;
        const size_t group = tid / (s.p.block * s.sharing);
        const size_t counter = s.stride ? group * s.p.block + tid % s.p.block : 0;
        sums[counter] += results[tid];
    }
    // Check untouched words between strided counters, too.
    const size_t step = std::max(1u, s.stride / 4);
    for (size_t i = 0; i < data.size(); ++i) {
        if (i % step ? data[i] != s.initial() : !verify_word(s, data[i], sums[i / step])) {
            std::fprintf(stderr, "atomic counter or return checksum mismatch at word %zu\n", i);
            return false;
        }
    }
    return true;
}
} // namespace atomic_bench
