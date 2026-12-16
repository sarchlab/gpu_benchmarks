#ifndef CU_ISSUE_LAYOUT_H
#define CU_ISSUE_LAYOUT_H

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace cu_issue {
constexpr uint32_t ring_bytes = 512u * 1024;
constexpr uint32_t untouched = 0xffffffffu;

struct Case {
    std::string family, program, shape, pattern;
    uint32_t rounds = 16, groups = 1, waves = 1, k = 0;
    uint32_t instruction_stride = 0, group_stride = 0;

    std::string symbol() const {
        return family + "_" + program + (family == "cu_vmem" ? "_k" + std::to_string(k) : "");
    }
    bool read() const { return program == "read" || program == "control_read"; }
    uint32_t data_words() const { return family == "cu_vmem" ? groups * ring_bytes / 4 : 1; }
    uint32_t status_words() const { return groups * 32; }

    uint32_t wave_result(uint32_t group, uint32_t wave) const {
        if (family == "cu_vmem") return 0;
        if (family == "cu_grid") {
            if (program == "empty") return untouched;
            const uint32_t index = group * 256 + wave * 64 + 16 * 4 * 256;
            return index ^ (index << 2) ^ (index ^ 0x5a5a5a5au);
        }
        const uint32_t id = wave * 64;
        uint32_t acc[4] = {id, id, id, id};
        uint32_t branch_count = 0;
        const bool address = program.find("address_") == 0;
        const bool independent = program.find("independent") != std::string::npos;
        for (uint32_t n = rounds; n > 0; --n) {
            for (uint32_t j = 0; j < k; ++j) {
                uint32_t &a = acc[independent ? j % 4 : 0];
                a = address ? ((a + 1) << 2) ^ id : a + 4;
            }
            if ((address || program == "compare_branch") && (n & 1)) ++branch_count;
        }
        return acc[0] + acc[1] + acc[2] + acc[3] + branch_count;
    }
};

inline uint32_t number(const std::string &input, std::initializer_list<uint32_t> allowed)
{
    for (auto n : allowed) if (input == std::to_string(n)) return n;
    throw std::invalid_argument("invalid numeric parameter: " + input);
}

inline bool one_of(const std::string &s, std::initializer_list<const char *> values)
{
    return std::find(values.begin(), values.end(), s) != values.end();
}

// The only sparse dimension is the VMEM shape. Every K is measured at one WG;
// three representative K values are crossed with amplified grids.
inline void parse_shape(Case &c)
{
    for (uint32_t g : {1u, 8u, 64u}) {
        for (uint32_t k = 1; k <= 64; ++k) {
            if (k > 16 && k != 32 && k != 64) continue;
            if (g != 1 && k != 1 && k != 4 && k != 16) continue;
            if (c.shape == "k" + std::to_string(k) + "_g" + std::to_string(g)) {
                c.k = k;
                c.groups = g;
                return;
            }
        }
    }
    throw std::invalid_argument("unsupported VMEM shape");
}
}
#endif
