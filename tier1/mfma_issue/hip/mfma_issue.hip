#include "../../../common_hip/gfx942_diagnostic.h"
using namespace diagnostic;
extern "C" const unsigned char _binary_mfma_issue_hsaco_start[];

static double measure(hipModule_t module, Parameters &params) {
    u32 instructions = params.number("instructions", 256, 16, 65536);
    u32 waves = params.number("num_waves", 1, 1, 16);
    auto dtype = params.choice("dtype", {"fp16", "bf16", "fp8"});
    u32 chains = params.number("chains", 1, 1, 4);
    if (instructions % 16 || (chains != 1 && chains != 4))
        fail("expected multiples of 16 instructions and 1 or 4 accumulator chains");
    auto symbol = "mfma_" + dtype + "_c" + std::to_string(chains);
    u32 elements = 64 * waves * chains * 4;
    auto out = output<float>(elements);
    u32 pad = 0;
    void *args[] = {&out, &instructions, &pad};
    double ms = launch(module, symbol, params, 1, 64 * waves, args);
    if (bench_cpu_verify()) {
        float expected = (dtype == "fp8" ? 32 : 16) * (instructions / chains);
        for (float v : readback(out, elements))
            if (v != expected) fail("invalid matrix accumulator");
    }
    BENCH_TIMING_CHECK(hipFree(out));
    return ms;
}

int main(int argc, char **argv) {
    return run(argc, argv, _binary_mfma_issue_hsaco_start, measure);
}
