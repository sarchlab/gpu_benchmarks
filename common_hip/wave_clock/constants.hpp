#pragma once
#include "measure.hpp"
#include <map>
#include <mutex>

namespace wave_clock {

// Every supported ToSymbol call is synchronous and writes a prefix of an
// otherwise read-only symbol. Keep the source addresses only in this process.
struct Constants {
    struct Update { size_t bytes; uint64_t epoch; };
    std::mutex lock;
    std::map<uint64_t, std::map<uint64_t, Update>> by_executable;
    uint64_t epoch = 0;

    void written(uint64_t executable, uint64_t address, size_t bytes) {
        require(executable && address && bytes && bytes <= UINT64_MAX-address,
                "invalid constant update");
        std::lock_guard<std::mutex> guard(lock);
        auto &update = by_executable[executable][address];
        update.bytes = std::max(bytes, update.bytes);
        update.epoch = ++epoch;
    }

    void forget(uint64_t executable) {
        std::lock_guard<std::mutex> guard(lock);
        by_executable.erase(executable);
    }

    // Clones are per selected kernel and queue. An unrelated module unload
    // may evict all clones, but must preserve the original's updates.
    template<typename Copy>
    void apply(uint64_t executable, uint64_t src_base, uint64_t dst_base,
               const std::map<uint64_t, uint64_t> &ranges, uint64_t &seen, Copy copy) {
        std::lock_guard<std::mutex> guard(lock);
        if (seen == epoch) return;
        auto updates = by_executable.find(executable);
        if (updates != by_executable.end()) {
            for (auto &[address, update] : updates->second) {
                if (update.epoch <= seen) continue;
                uint64_t offset = address - src_base;
                auto range = ranges.find(offset);
                require(address >= src_base && range != ranges.end() &&
                        update.bytes <= range->second && offset <= UINT64_MAX-dst_base &&
                        update.bytes <= UINT64_MAX-(dst_base+offset),
                        "constant outside a recognized read-only data symbol");
                copy(dst_base + offset, address, update.bytes);
            }
        }
        seen = epoch;
    }
};
}  // namespace wave_clock
