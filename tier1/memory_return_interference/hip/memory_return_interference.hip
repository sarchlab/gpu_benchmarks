#include "../../../common_hip/gfx942_diagnostic.h"
using namespace diagnostic;
extern "C" const unsigned char _binary_memory_return_interference_hsaco_start[];

// 128-byte lines. Three chains occupy lines 0..47. Each link holds a
// byte offset from data. The last value identifies the conditioning path.
static std::vector<u32> make_input() {
    std::vector<u32> data(64 * 32);
    for (u32 base : {0, 16, 32}) {
        for (u32 i = 0; i < 16; ++i) {
            auto index = (base + 5*i % 16) * 32;
            data[index] = (i == 15) ? 7000 + base : (base + 5*(i+1) % 16) * 128;
        }
    }
    for (u32 w = 0; w < 16; ++w)
        for (u32 j = 0; j < 14; ++j)
            data[(48+w)*32+j] = 1000 + 16*w + j;
    return data;
}

static void emit_placement(const std::vector<u32> &out) {
    std::ostringstream os;
    os << R"({"type":"placement","waves":[)";
    for (u32 w = 0; w < 2; ++w) {
        const auto slot = &out[16 + 8*w];
        const auto begin = (uint64_t(slot[1]) << 32) | slot[0];
        const auto end = (uint64_t(slot[3]) << 32) | slot[2];
        if (begin > end || end == UINT64_MAX || std::find(slot+4, slot+8, UINT32_MAX) != slot+8)
            fail("invalid placement record");
        if (w) os << ',';
        os << "{\"hw_id\":" << slot[4] << ",\"xcc_id\":" << slot[5]
           << ",\"end_hw_id\":" << slot[6] << ",\"end_xcc_id\":" << slot[7]
           << ",\"begin_tick\":\"" << begin << "\",\"end_tick\":\"" << end << "\"}";
    }
    std::cout << os.str() << "]}\n";
}

template <bool observe>
static double measure(hipModule_t module, Parameters &p) {
    u32 loads = p.number("probe_loads", 16, 0, 256);
    auto mode = p.choice("mode", {"wave", "burst", "group"});
    auto path = p.choice("path", {"vector", "scalar"});
    u32 waves = p.number("num_waves", 2, 1, 16);
    u32 lane = p.number("probe_lane", 0, 0, 32);
    u32 cold = p.choice("interferer_state", {"cold", "hot"}) == "cold";
    u32 group = mode == "group";
    if (observe && (!group || !bench_cpu_verify())) fail("placement requires verified group mode");
    if (mode == "burst") {
        if (waves != 1 || loads > 14 || lane > 1 || path != "vector")
            fail("burst needs 1 vector wave, 0..14 loads and lane 0 or 1");
    } else if (group) {
        if (waves != 2 || lane) fail("group needs 2 waves and lane 0");
    } else {
        if (waves < 2 || (waves & (waves-1))) fail("wave needs 2, 4, 8 or 16 waves");
        if (lane && (waves != 2 || path != "vector" ||
                     (lane != 1 && lane != 4 && lane != 16 && lane != 32)))
            fail("lane rotations 1,4,16,32 require two vector waves");
    }

    const auto input = make_input();
    u32 *data;
    BENCH_TIMING_CHECK(hipMalloc(&data, input.size() * sizeof(u32)));
    if (reinterpret_cast<uintptr_t>(data) % 128) fail("unaligned data");
    BENCH_TIMING_CHECK(hipMemcpy(data, input.data(), input.size() * sizeof(u32), hipMemcpyHostToDevice));
    constexpr u32 words = observe ? 32 : 16;
    auto out = output<u32>(words);
    void *args[] = {&data, &out, &loads, &lane, &cold, &group};
    auto symbol = (observe ? "observe_" : "return_") + (mode == "burst" ? mode : path);
    double time = launch(module, symbol, p, group ? 2 : 1, group ? 64 : waves * 64, args);

    if (bench_cpu_verify()) {
        auto result = readback(out, words);
        if (readback(data, input.size()) != input) fail("changed input");
        std::vector<u32> expected(16, UINT32_MAX);
        const u32 prime = 7000 + cold * 16;
        if (mode == "burst") {
            expected[0] = prime + 640 + 1000;  // first link and hot probe primer
            for (u32 j = 0; j < loads; ++j) expected[0] += 1000 + j;
        } else {
            expected[0] = prime + 7000;
            for (u32 w = 1; w < waves; ++w)
                expected[w] = (1 + loads) * (1000 + 16*w) + group * 7032;
        }
        if (!std::equal(expected.begin(), expected.end(), result.begin())) fail("wrong wave output");
        if (observe) emit_placement(result);
    }
    BENCH_TIMING_CHECK(hipFree(out));
    BENCH_TIMING_CHECK(hipFree(data));
    return time;
}

int main(int argc, char **argv) {
    const bool observe = argc > 1 && !std::strcmp(argv[1], "--observe");
    return run(argc - observe, argv + observe, _binary_memory_return_interference_hsaco_start,
               observe ? measure<true> : measure<false>);
}
