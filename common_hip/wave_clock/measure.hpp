#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <limits>
#include <utility>
#include <vector>

namespace wave_clock {

inline void require(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

constexpr uint64_t frequency = 100000000;  // CDNA3 and CDNA4 wall clock
constexpr uint64_t tick_ns = 1000000000 / frequency;
constexpr uint64_t budget = 2ull << 30;

struct Pair {
    uint64_t begin, end;
};

struct Trailer {
    uint64_t output;
    uint32_t groups_x, groups_xy, waves_per_group, local_x, local_xy, stamp;
};

static_assert(sizeof(Pair) == 16 && sizeof(Trailer) == 32);

// Stamp the high 20 bits of the first tick. The simulator passes zero
// and reads raw ticks. On hardware, rotate the process-wide dispatch
// sequence by a random starting point, excluding zero and never wrapping.
constexpr uint32_t stamp_count = (1u << 20) - 1;
constexpr uint64_t wave_limit = uint64_t{1} << 44;
inline uint32_t launch_stamp(uint64_t id, uint32_t seed) {
    require(id && id <= stamp_count, "wave clock launch stamps exhausted");
    return static_cast<uint32_t>((id - 1 + seed) % stamp_count + 1) << 12;
}

inline Pair decode_pair(Pair value, uint32_t stamp) {
    // Two distinct stamps decode the same stored start at least 2^44
    // ticks apart. At most one can be within a wave of the raw end.
    value.begin ^= uint64_t{stamp} << 32;
    require(value.begin && value.end >= value.begin &&
            value.end - value.begin < wave_limit, "missing or stale wave record");
    return value;
}

template <typename Dispatch>
size_t layout(const Dispatch &p, Trailer *trailer) {
    uint64_t groups = 1, threads = 1;
    auto multiply = [&](uint32_t dim, uint32_t size) {
        require(dim && size && dim % size == 0, "non-uniform grid");
        threads *= size;
        groups *= dim / size;
        require(threads <= 1024 && groups <= budget / sizeof(Pair),
                "invalid or excessive grid");
    };
    multiply(p.grid_size_x, p.workgroup_size_x);
    trailer->groups_x = groups;
    trailer->local_x = threads;
    multiply(p.grid_size_y, p.workgroup_size_y);
    trailer->groups_xy = groups;
    trailer->local_xy = threads;
    multiply(p.grid_size_z, p.workgroup_size_z);
    trailer->waves_per_group = (threads + 63) / 64;
    size_t waves = groups * trailer->waves_per_group;
    require(waves <= budget / sizeof(Pair), "dispatch exceeds wave scratch budget");
    return waves;
}


// A block joins consecutive launches on one queue. Keeping a launch in
// one block lets even a very large grid use one contiguous output address.
// Cap transfers independently so it never requires an equally large host log.
constexpr size_t copy_waves = (32u << 20) / sizeof(Pair);
inline size_t block_waves(size_t waves) {
    require(waves && waves <= budget / sizeof(Pair), "invalid log size");
    return std::max(waves, std::clamp(4 * waves, copy_waves / 8, copy_waves));
}

template <class Record>
struct LogBlock {
    size_t capacity;
    size_t used = 0;
    std::vector<Record> records;

    bool fits(size_t waves) const {
        return records.size() < 4096 && waves <= capacity - used;
    }

    size_t append(Record record) {
        require(record.waves && fits(record.waves), "log block exhausted");
        size_t offset = used;
        used += record.waves;
        records.push_back(std::move(record));
        return offset;
    }

    // Completion is retired in submission order, after a system release.
    bool ready(uint64_t completed) const {
        return !records.empty() && records.back().id <= completed;
    }

    template <class Copy, class Emit>
    void read(Pair *buffer, size_t window, Copy copy, Emit emit) const {
        require(buffer && window, "missing transfer buffer");
        size_t offset = 0, end = 0;
        for (const auto &record : records) {
            Pair span{std::numeric_limits<uint64_t>::max(), 0};
            for (size_t i = 0; i < record.waves; ++i, ++offset) {
                if (offset == end) {
                    size_t count = std::min(window, used - offset);
                    copy(offset, count);
                    end += count;
                }
                auto value = decode_pair(buffer[offset % window], record.stamp);
                span.begin = std::min(span.begin, value.begin);
                span.end = std::max(span.end, value.end);
            }
            require(span.end > span.begin && span.end <= std::numeric_limits<uint64_t>::max()/tick_ns,
                    "invalid hardware clock interval");
            emit(record, span);
        }
    }
};
}  // namespace wave_clock
