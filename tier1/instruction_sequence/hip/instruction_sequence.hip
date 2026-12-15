// Share the explicit launch, sentinel, verification and legacy kernel paths.
#include "../../loop_wait/hip/loop_wait_host.h"
#include "sequence.h"

extern "C" const unsigned char _binary_sequence_hsaco_start[];

struct Pair {
    const char *name;
    int increment;
};

#define PAIR(name, increment, lds) {#name, increment},
#define GAP(name, lds, gap) gap,
static const Pair pairs[] = {SEQ_PAIRS(PAIR)};
static const int gaps[] = {SEQ_GAPS(GAP, , )};

int main()
{
    const char *pattern = lk_string_param("BENCH_PARAM_pattern", "dependency_chain");
    const bool placement = !strcmp(pattern, "loop_layout");
    if (placement || !strcmp(pattern, "loop_control")) {
        const char *layout = lk_string_param("BENCH_PARAM_layout",
                                            placement ? "entry_offset_0" : LAYOUT_NAMES[0]);
        if (placement != (strncmp(layout, "entry_offset_", 13) == 0))
            lk_fail("layout does not match pattern");
        return run_loop_wait(layout, placement ? "v_add_u32" : LK_VALU_NAMES[0],
                             placement ? 2 : DEFAULT_OPS_PER_ITER, pattern);
    }
    if (strcmp(pattern, "dependency_chain")) lk_fail("unknown pattern");

    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char *pair = lk_string_param("BENCH_PARAM_instruction_pair", pairs[0].name);
    const char *mode = lk_string_param("BENCH_PARAM_dependency", "dependent");
    if (strcmp(mode, "dependent") && strcmp(mode, "independent")) lk_fail("unknown dependency");
    int gap = lk_int_param("BENCH_PARAM_instruction_gap", 0);
    bool supported = false;
    for (int n : gaps) supported |= gap == n;
    if (!supported) lk_fail("unsupported instruction_gap");
    const int waves = lk_int_param("BENCH_PARAM_num_waves", 1);
    if (waves != 1 && waves != 4 && waves != 16) lk_fail("unsupported num_waves");
    const int count = lk_int_param("BENCH_PARAM_iterations", 4096);
    if (count < 1 || lk_int_param("BENCH_PARAM_num_blocks", 1) != 1 ||
        lk_int_param("BENCH_PARAM_threads_per_block", 64 * waves) != 64 * waves)
        lk_fail("expected positive iterations and one workgroup of num_waves x 64 threads");

    for (const auto &p : pairs) {
        if (strcmp(p.name, pair)) continue;
        char name[80], params[240];
        snprintf(name, sizeof(name), "seq_%s_%s_g%d", pair, mode, gap);
        snprintf(params, sizeof(params),
                 "\"pattern\":\"dependency_chain\",\"instruction_pair\":\"%s\","
                 "\"dependency\":\"%s\",\"instruction_gap\":%d,\"num_waves\":%d,"
                 "\"filler_instruction\":\"%s\"",
                 pair, mode, gap, waves, !strcmp(pair, "valu_valu") ? "v_lshlrev_b32" : "v_add_u32");
        lk_run(_binary_sequence_hsaco_start, name, params, {count, 1, waves * 64},
               uint32_t(count) * uint32_t(p.increment));
        return EXIT_SUCCESS;
    }
    lk_fail("unknown instruction_pair");
}
