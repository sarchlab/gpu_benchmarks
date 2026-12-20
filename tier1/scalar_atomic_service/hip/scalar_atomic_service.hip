#include "../../../common_hip/gfx942_scalar.h"
using namespace diagnostic;
extern "C" const unsigned char _binary_scalar_atomic_service_hsaco_start[];

static double measure(hipModule_t module, Parameters &p) {
    ScalarCase c{p.number("iterations", 8, 1, 64),
                 p.number("num_blocks", 1152, 1, 1152),
                 p.number("sectors", 4, 1, 64),
                 "service_" + p.choice("operation", {"dec", "load", "add"}),
                 p.number("start_sector", 0, 0, 255),
                 p.number("spacing_sectors", 1, 1, 255),
                 p.number("spread", 1, 0, 1)};
    return c.measure(module, p);
}

int main(int argc, char **argv) {
    return run(argc, argv, _binary_scalar_atomic_service_hsaco_start, measure);
}
