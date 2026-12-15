#pragma once

#include "../../../common_hip/gfx942_loop_host.h"
#include "loop_wait_kernels.h"

/* The assembled code object, embedded by the Makefile (ld -r -b binary). */
extern "C" const unsigned char _binary_loop_wait_kernels_hsaco_start[];

// ---------------------------------------------------------------------------
// The kernel set (single-sourced with the assembly)
// ---------------------------------------------------------------------------

#define LW_LAYOUT_NAME(layout, a) #layout,
#define LW_OPS_PER_ITER_VALUE(a, b, k) k,
#define LW_ENTRY_NAME(offset) "entry_offset_" #offset,

static const char *const LAYOUT_NAMES[] = {LW_FOR_EACH_LAYOUT(LW_LAYOUT_NAME, )};
static const int LAYOUT_COUNT = sizeof(LAYOUT_NAMES) / sizeof(LAYOUT_NAMES[0]);

static const char *const ENTRY_NAMES[] = {LW_FOR_EACH_ENTRY_OFFSET(LW_ENTRY_NAME)};
static const int ENTRY_COUNT = sizeof(ENTRY_NAMES) / sizeof(ENTRY_NAMES[0]);

/* Loop-body sizes that have a kernel. */
static const int OPS_PER_ITER_VALUES[] = {LW_FOR_EACH_OPS_PER_ITER(LW_OPS_PER_ITER_VALUE, , )};

static const int DEFAULT_OPS_PER_ITER = 4;

// ---------------------------------------------------------------------------
// Shared legacy entry point
// ---------------------------------------------------------------------------

static int run_loop_wait(const char *default_layout, const char *default_instruction, int default_ops,
                         const char *pattern = nullptr)
{
    /* Line-buffer stdout so JSON lines are flushed promptly. */
    setvbuf(stdout, NULL, _IOLBF, 0);

    const char *layout = lk_string_param("BENCH_PARAM_layout", default_layout);
    const char *instruction_name =
        lk_string_param("BENCH_PARAM_instruction", default_instruction);
    const int ops_per_iter = lk_int_param("BENCH_PARAM_ops_per_iter", default_ops);

    if (lk_index_of(layout, LAYOUT_NAMES, LAYOUT_COUNT) == LAYOUT_COUNT) {
        if (lk_index_of(layout, ENTRY_NAMES, ENTRY_COUNT) == ENTRY_COUNT) lk_fail("Unknown layout");
        if (strcmp(instruction_name, "v_add_u32") != 0 || ops_per_iter != 2) {
            lk_fail("entry_offset layouts require v_add_u32 and ops_per_iter=2");
        }
    }

    const int instruction = lk_index_of(instruction_name, LK_VALU_NAMES, LK_VALU_COUNT);
    if (instruction == LK_VALU_COUNT) lk_fail("Unknown instruction");

    bool has_kernel = false;
    for (int k : OPS_PER_ITER_VALUES) has_kernel = has_kernel || k == ops_per_iter;
    if (!has_kernel) lk_fail("No kernel for this ops_per_iter");

    const LkLaunch launch = lk_launch_params();

    char kernel_name[64];
    snprintf(kernel_name, sizeof(kernel_name), "lw_%s_%s_k%d", layout, instruction_name,
             ops_per_iter);

    /* A layout moves instructions around but every copy is X = op(X, ...), so
     * X saw every VALU instruction the loop executed, whatever the layout. */
    const uint64_t expected = bench_cpu_verify() ? lk_reference(
        static_cast<LkValu>(instruction),
        static_cast<uint64_t>(ops_per_iter) * static_cast<uint64_t>(launch.iterations)) : 0;

    char workload_params[192];
    snprintf(workload_params, sizeof(workload_params),
             "\"layout\":\"%s\",\"instruction\":\"%s\",\"ops_per_iter\":%d", layout,
             instruction_name, ops_per_iter);

    if (pattern) {
        const size_t n = strlen(workload_params);
        snprintf(workload_params + n, sizeof(workload_params) - n, ",\"pattern\":\"%s\"", pattern);
    }
    lk_run(_binary_loop_wait_kernels_hsaco_start, kernel_name, workload_params, launch,
           expected);
    return EXIT_SUCCESS;
}
