/**
 * loop_wait.hip
 *
 * Host program of the loop_wait microbenchmark (AMD gfx942 only).
 *
 * The timed kernels are hand-written assembly (loop_wait_kernels.S), assembled
 * into a code object that the Makefile embeds in this executable. Every kernel
 * runs `ops_per_iter` copies of one VALU instruction and the three
 * loop-control instructions per iteration; `layout` says how the loop is laid
 * out. Comparing a layout with the instruction_cost loop of the same
 * instruction and `ops_per_iter` shows what the layout costs per iteration.
 *
 * Environment variables:
 *   BENCH_PARAM_iterations         loop iterations per thread (>= 1)
 *   BENCH_PARAM_layout             how the loop is laid out
 *   BENCH_PARAM_instruction        VALU instruction in the loop body
 *   BENCH_PARAM_ops_per_iter       copies of the instruction per iteration
 *   BENCH_PARAM_num_blocks
 *   BENCH_PARAM_threads_per_block
 *   BENCH_PARAM_vector_add_warmup  (default false; see bench_timing.h)
 *
 * Measurement: the selected kernel is launched and timed EXACTLY ONCE per
 * process. After the timed bracket every thread's stored result is compared
 * with a CPU reference; a mismatch is a fatal error. Output: one
 * {"type":"kernel",...} JSON line named after the launched kernel, then a
 * summary.
 */

#include "loop_wait_host.h"

int main()
{
    return run_loop_wait(LAYOUT_NAMES[0], LK_VALU_NAMES[0], DEFAULT_OPS_PER_ITER);
}
