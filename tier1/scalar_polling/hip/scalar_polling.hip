#include "../../../common_hip/gfx942_scalar.h"
using namespace diagnostic;
extern "C" const unsigned char _binary_scalar_polling_hsaco_start[];

static double measure(hipModule_t module, Parameters &p) {
    ScalarCase c{p.number("iterations", 8, 1, 64),
                 p.number("num_blocks", 1, 1, 1152),
                 p.number("sectors", 1, 1, 64),
                 "poll_" + p.choice("init", {"clean", "store", "dec"})};
    if (c.operation != "poll_clean" && c.blocks > 16 * c.sectors)
        fail("initializing waves need exclusive dwords");
    return c.measure(module, p);
}

int main(int argc, char **argv) {
    return run(argc, argv, _binary_scalar_polling_hsaco_start, measure);
}
