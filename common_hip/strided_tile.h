#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

// Fixed 64-lane global dword layout. Private waves have disjoint cache lines.
struct StridedTile {
    uint32_t width, row_stride;
    bool interleave;

    uint32_t shift() const { return __builtin_ctz(width); }
    uint32_t span() const { return (64 / width - 1) * row_stride + 4 * width; }
    uint32_t pitch() const { return (span() + 127) & ~127u; }

    uint32_t offset(uint32_t thread, uint32_t wave_pitch) const {
        const uint32_t lane = thread % 64;
        const uint32_t logical = interleave ? (lane / 16) * 16 + (lane % 2) * 8 + (lane % 16) / 2 : lane;
        return thread / 64 * wave_pitch + logical / width * row_stride + 4 * (logical % width);
    }

    std::string metadata() const {
        return ",\"sweep\":\"tile\",\"tile_width\":" + std::to_string(width) +
               ",\"row_stride_bytes\":" + std::to_string(row_stride) +
               ",\"lane_order\":\"" + (interleave ? "interleave" : "linear") + "\"";
    }
};

inline bool tile_sweep() {
    const char *s = getenv("BENCH_PARAM_sweep");
    return s && !strcmp(s, "tile");
}

// Included after the benchmark's existing parameter readers.
inline StridedTile parse_tile(bool enabled, uint32_t waves, uint32_t stride, bool shared, bool temporal_global) {
    if (!enabled) {
        if (getenv("BENCH_PARAM_tile_width") || getenv("BENCH_PARAM_row_stride_bytes") ||
            getenv("BENCH_PARAM_lane_order")) fail("Tile parameters require sweep=tile");
        return {};
    }
    StridedTile t{parameter("BENCH_PARAM_tile_width", 8, {2, 4, 8, 16}),
                  parameter("BENCH_PARAM_row_stride_bytes", 448, {256, 384, 448, 512, 576, 1024}),
                  setting("BENCH_PARAM_lane_order", "linear", "interleave")};
    if (!temporal_global || stride != 4 || (waves != 1 && waves != 4 && waves != 16) || (!shared && waves == 1))
        fail("Tile requires global T, lane_stride_bytes=4 and 1 shared or 4/16 shared or private waves");
    if (t.interleave && (!shared || waves == 4 || t.width != 8 || (t.row_stride != 448 && t.row_stride != 512)))
        fail("Interleave requires 1 or 16 shared waves, width 8 and 448 or 512 byte row stride");
    return t;
}
