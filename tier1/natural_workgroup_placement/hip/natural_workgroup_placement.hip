#include "bench_timing.h"

#include <cstdint>
#include <cstring>
#include <sstream>
#include <vector>

extern "C" __global__ void natural_workgroup_placement(uint2 *records) {
    if (threadIdx.x || threadIdx.y || threadIdx.z) return;
    unsigned hw, xcc;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc));
    unsigned i = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    records[i] = make_uint2(hw, xcc);
}

int main() {
    const char *size = getenv("BENCH_PARAM_n");
    if (!size) size = "4";
    char *end;
    long n = strtol(size, &end, 10);
    const char *shape = getenv("BENCH_PARAM_shape");
    if (!shape) shape = "linear";
    if (*end || n < 4 || n > 12 || (strcmp(shape, "linear") && strcmp(shape, "cubic"))) {
        fprintf(stderr, "Expected n in [4,12] and shape linear or cubic\n");
        return 1;
    }
    if (getenv("HSA_CU_MASK") || getenv("ROC_GLOBAL_CU_MASK")) {
        fprintf(stderr, "Unset HSA_CU_MASK and ROC_GLOBAL_CU_MASK for unmasked placement\n");
        return 1;
    }

    unsigned total = n * n * n;
    dim3 grid = strcmp(shape, "linear") == 0 ? dim3(total) : dim3(n, n, n);
    uint2 *device;
    BENCH_TIMING_CHECK(hipMalloc(&device, total * sizeof(uint2)));
    BENCH_TIMING_CHECK(hipMemset(device, 0xff, total * sizeof(uint2)));

    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    bench_lap_t lap = bench_time_op(&timer, [&]() {
        natural_workgroup_placement<<<grid, dim3(8, 8, 8)>>>(device);
    });
    bench_timer_destroy(&timer);

    std::vector<uint2> host(total);
    BENCH_TIMING_CHECK(hipMemcpy(host.data(), device, total * sizeof(uint2), hipMemcpyDeviceToHost));
    BENCH_TIMING_CHECK(hipFree(device));
    std::ostringstream params;
    params << "\"n\":" << n << ",\"shape\":\"" << shape
           << "\",\"record_fields\":[\"x\",\"y\",\"z\",\"hw_id\",\"xcc_id\"],\"records\":[";
    for (unsigned i = 0; i < total; ++i) {
        if (host[i].x == UINT32_MAX || host[i].y == UINT32_MAX) {
            fprintf(stderr, "Missing placement record for workgroup %u\n", i);
            return 1;
        }
        if (i) params << ',';
        params << '[' << i % grid.x << ',' << i / grid.x % grid.y << ','
               << i / (grid.x * grid.y) << ',' << host[i].x << ',' << host[i].y << ']';
    }
    params << ']';
    bench_emit_iter("natural_workgroup_placement", 0, &lap, params.str().c_str());
    bench_emit_summary(lap.gpu_ms);
}
