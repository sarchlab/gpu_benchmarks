#include "../../../common_hip/gfx942_diagnostic.h"
using namespace diagnostic;
extern "C" const unsigned char _binary_instruction_fetch_interference_hsaco_start[];

static double measure(hipModule_t module, Parameters &params) {
    u32 iterations = params.number("probe_iterations", 64, 0, 65535);
    u32 waves = params.number("num_waves", 2, 2, 16);
    u32 cold = params.choice("interferer_state", {"cold", "hot"}) == "cold";
    auto out = output<u32>(waves);
    void *args[] = {&out, &iterations, &cold};
    double ms = launch(module, "instruction_fetch_interference", params, 1, 64 * waves, args);
    if (bench_cpu_verify()) {
        auto actual = readback(out, waves);
        if (actual[0] != 32 + (cold << 16)) fail("incorrect interferer traversal");
        for (u32 i = 1; i < waves; ++i) {
            if (actual[i] != (i << 16) + iterations + 1) fail("incorrect probe count");
        }
    }
    BENCH_TIMING_CHECK(hipFree(out));
    return ms;
}

int main(int argc, char **argv) {
    return run(argc, argv, _binary_instruction_fetch_interference_hsaco_start, measure, false);
}
