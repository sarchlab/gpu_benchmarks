#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct Solution {
    std::string algorithm;
    uint64_t id;
    size_t workspace;
};

using Catalog = std::map<int, std::vector<Solution>>;

// Honor the requested algorithm. If its preferred MI300X solver is absent
// at any size, try a common solver ID in that family, then the first reported
// solver in the family for this size. Never label another family as this one.
inline Solution select_solution(const Catalog& series, int size,
                                const std::string& family, uint64_t preferred) {
    const auto& offered = series.at(size);
    auto common = [&](uint64_t id) {
        return std::all_of(series.begin(), series.end(), [&](const auto& item) {
            return std::any_of(item.second.begin(), item.second.end(), [&](const Solution& s) {
                return s.algorithm == family && s.id == id;
            });
        });
    };
    const Solution* chosen = nullptr;
    for (const auto& s : offered) {
        if (s.algorithm != family) continue;
        if (s.id == preferred && common(s.id)) return s;
        if (!chosen || (common(s.id) && (!common(chosen->id) || s.id < chosen->id)))
            chosen = &s;
    }
    if (!chosen) throw std::runtime_error("MIOpen does not offer " + family + " for this size");
    return *chosen;
}
