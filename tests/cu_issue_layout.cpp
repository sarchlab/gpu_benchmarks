// CPU reference checks exercise status values and the sparse VMEM shape parser.
#include "../common_hip/cu_issue/layout.h"

#include <cassert>

int main()
{
    cu_issue::Case c;
    c.family = "cu_loop";
    c.rounds = 8;
    c.program = "loop_only";
    assert(c.wave_result(0, 1) == 256);
    c.program = "compare_branch";
    assert(c.wave_result(0, 1) == 260);
    c.program = "index_serial_k4";
    c.k = 4;
    assert(c.wave_result(0, 1) == 384);
    c.program = "address_serial_k4";
    assert(c.wave_result(0, 1) == 0xd8);
    c.program = "address_independent_k4";
    assert(c.wave_result(0, 1) == 0x01500054);

    c.family = "cu_grid";
    c.program = "empty";
    assert(c.wave_result(5, 2) == cu_issue::untouched);
    c.program = "control_read";
    const uint32_t last_byte_offset = (5 * 256 + 2 * 64 + 16384) * 4;
    assert(c.wave_result(5, 2) == (last_byte_offset ^ 0x5a5a5a5au));

    c.family = "cu_vmem";
    c.shape = "k64_g1";
    cu_issue::parse_shape(c);
    assert(c.k == 64 && c.groups == 1 && c.data_words() == 131072);
    c.shape = "k16_g64";
    cu_issue::parse_shape(c);
    assert(c.k == 16 && c.groups == 64 && c.status_words() == 2048);
    for (const char *shape : {"k0_g1", "k3_g64", "k64_g8", "k1_g0", "k1_g1x"}) {
        c.shape = shape;
        try {
            cu_issue::parse_shape(c);
            return 1;
        } catch (const std::invalid_argument &) {}
    }
}
