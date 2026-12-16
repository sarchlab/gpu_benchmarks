#define AITER_NO_TORCH_TYPES
#define ENABLE_ROPE_POSITIONS_INT32 1
#include "../aiter_common/bench.h"
#include "rope/rope_common.h"

template<class T>
struct Rotary {
    int rows, heads, columns;
    bench::Buffer<T> input, output;
    bench::Buffer<float> cos_cache, sin_cache;
    bench::Buffer<int32_t> positions;

    static double angle(int r, int j) {
        return r * std::pow(10000.0, -double(j)/64);
    }

    explicit Rotary(const bench::Case& c)
        : rows(c.rows), heads(c.extent), columns(heads*128), input(rows*columns),
          output(rows*columns), cos_cache(rows*64), sin_cache(rows*64), positions(rows) {
        input.fill(bench::value);
        cos_cache.fill([](int i){ return std::cos(angle(i/64, i%64)); });
        sin_cache.fill([](int i){ return std::sin(angle(i/64, i%64)); });
        positions.fill([](int i){ return i; });
    }

    void launch() {
        // Same specialization as rope_cached_positions_fwd_impl for contiguous
        // [rows, 1, heads, 128], NEOX, one shared frequency per channel pair.
        aiter::dispatch_1c_sbhd_cached_indirect<aiter::OpCachedFwd, ROTATE_STYLE_NEOX,
                                              true, false, true>(
            output.ptr, input.ptr, cos_cache.ptr, sin_cache.ptr, positions.ptr,
            rows, rows, 1, heads, 128, 64, columns, columns, 128, 1, columns, columns, 128, 1);
    }

    float reference(int r, int j) const {
        const int base = r*columns + j;
        const double a = angle(r, j%64);
        const float rotated = j%128 < 64 ? -bench::value(base+64) : bench::value(base-64);
        return bench::value(base)*float(std::cos(a)) + rotated*float(std::sin(a));
    }
};

int main(int argc, char** argv) {
    return bench::execute<Rotary>(argc, argv, "aiter_rope", "heads", "8");
}
