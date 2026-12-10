#pragma once

#include "../../../common_hip/bench_timing.h"

#include <cstdint>

struct instruction_chase_result {
    bench_lap_t lap;
    uint32_t visited;
};

inline instruction_chase_result run_instruction_chase(hipFunction_t kernel, unsigned passes) {
    uint32_t *output;
    BENCH_TIMING_CHECK(hipMalloc(&output, sizeof(uint32_t)));
    uint32_t visited = 0;
    BENCH_TIMING_CHECK(hipMemcpy(output, &visited, sizeof(visited), hipMemcpyHostToDevice));

    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    void *args[] = {&output, &passes};
    const bench_lap_t lap = bench_time_op(&timer, [&] {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, 64, 1, 1,
                                               0, nullptr, args, nullptr));
    });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify())
        BENCH_TIMING_CHECK(hipMemcpy(&visited, output, sizeof(visited), hipMemcpyDeviceToHost));
    BENCH_TIMING_CHECK(hipFree(output));
    return {lap, visited};
}
