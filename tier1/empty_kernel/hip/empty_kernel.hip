/**
 * empty_kernel.hip
 *
 * HIP port of the empty_kernel launch-overhead microbenchmark.
 * Compiles for both AMD (ROCm) and NVIDIA (HIP-on-CUDA) targets.
 *
 * By default, measures the time to launch a single empty kernel. The kernel does no
 * work, so the measured time is pure launch / dispatch / grid-scheduling
 * cost. Sweeping num_blocks and block_size shows how that overhead grows
 * with grid geometry.
 *
 * Two timings per launch, recorded for every iteration:
 *   - host_time_ms : host wall-clock for launch + completion — the full
 *                    round trip as seen by the host.
 *   - time_ms      : GPU event time bracketing the launch — the
 *                    device-side dispatch / grid-scheduling cost.
 *
 * Usage:
 *   ./empty_kernel [num_blocks] [block_size]
 *
 * Environment variables (override argv):
 *   BENCH_PARAM_num_blocks
 *   BENCH_PARAM_block_size
 *   BENCH_PARAM_stream_index (MI300X only, 2 or 4 among 8 nonblocking streams)
 *   BENCH_PARAM_launch_count (1–5, default 1)
 *   BENCH_PARAM_sync_mode (each or end, default each)
 *   BENCH_PARAM_launch_sequence (AAA, ABA, or BAA for three HIP launches)
 *   BENCH_PARAM_release_fence (none, agent, or system for direct AQL on MI300X)
 * The ordinary single-launch run emits one timing record and a summary.
 * In relaunch runs, use ROCm kernel trace to time individual dispatches.
 * HIP events also report each synchronized launch or the whole queued sequence.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../../../common_hip/bench_timing.h"

#define HIP_CHECK(call) BENCH_TIMING_CHECK(call)

#if defined(__HIP_PLATFORM_AMD__)
#include "empty_kernel_aql.h"
#endif

static const int DEFAULT_NUM_BLOCKS = 1024;
static const int DEFAULT_BLOCK_SIZE = 256;
static const int MAX_LAUNCH_COUNT = 5;

__global__ void empty_kernel() {}
extern "C" __global__ void empty_kernel_b() {}

int main(int argc, char *argv[])
{
    setvbuf(stdout, NULL, _IOLBF, 0);

    const char *env_val;

    int num_blocks = DEFAULT_NUM_BLOCKS;
    env_val = getenv("BENCH_PARAM_num_blocks");
    if (env_val)        num_blocks = atoi(env_val);
    else if (argc >= 2) num_blocks = atoi(argv[1]);
    if (num_blocks <= 0) { fprintf(stderr, "Invalid num_blocks\n"); return EXIT_FAILURE; }

    int block_size = DEFAULT_BLOCK_SIZE;
    env_val = getenv("BENCH_PARAM_block_size");
    if (env_val)        block_size = atoi(env_val);
    else if (argc >= 3) block_size = atoi(argv[2]);
    if (block_size <= 0 || block_size > 1024) { fprintf(stderr, "Invalid block_size\n"); return EXIT_FAILURE; }

    const char *sequence = getenv("BENCH_PARAM_launch_sequence");
    int launch_count = sequence ? 3 : 1;
    if (const char *count = getenv("BENCH_PARAM_launch_count")) {
        char *end = nullptr;
        const long parsed = strtol(count, &end, 10);
        if (end == count || *end != '\0' || parsed < 1 || parsed > MAX_LAUNCH_COUNT) {
            fprintf(stderr, "launch_count must be 1 through 5\n");
            return EXIT_FAILURE;
        }
        launch_count = static_cast<int>(parsed);
    }
    const char *sync_mode = getenv("BENCH_PARAM_sync_mode");
    if (!sync_mode)
        sync_mode = "each";
    const bool sync_each = strcmp(sync_mode, "each") == 0;
    if (!sync_each && strcmp(sync_mode, "end") != 0) {
        fprintf(stderr, "sync_mode must be each or end\n");
        return EXIT_FAILURE;
    }

    if (sequence && (launch_count != 3 ||
                     (strcmp(sequence, "AAA") && strcmp(sequence, "ABA") && strcmp(sequence, "BAA")))) {
        fprintf(stderr, "launch_sequence must be AAA, ABA, or BAA and requires launch_count=3\n");
        return EXIT_FAILURE;
    }
    int stream_index = 0;
#if defined(__HIP_PLATFORM_AMD__)
    if (const char *index = getenv("BENCH_PARAM_stream_index")) {
        if (strcmp(index, "2") && strcmp(index, "4")) {
            fprintf(stderr, "stream_index must be 2 or 4\n");
            return EXIT_FAILURE;
        }
        const char *limit = getenv("GPU_MAX_HW_QUEUES");
        if (!limit || strcmp(limit, "8") || bench_vector_add_warmup() || getenv("BENCH_PARAM_release_fence")) {
            fprintf(stderr, "stream_index requires GPU_MAX_HW_QUEUES=8, no warmer and HIP dispatch\n");
            return EXIT_FAILURE;
        }
        stream_index = atoi(index);
    }
#endif
    if (const char *release = getenv("BENCH_PARAM_release_fence")) {
        if (sequence) {
            fprintf(stderr, "launch_sequence requires the HIP launch path\n");
            return EXIT_FAILURE;
        }
#if defined(__HIP_PLATFORM_AMD__)
        return run_empty_kernel_aql(argv[0], num_blocks, block_size, launch_count,
                                    sync_each, release);
#else
        fprintf(stderr, "direct AQL release_fence requires ROCm\n");
        return EXIT_FAILURE;
#endif
    }

    int device_id = 0;
    HIP_CHECK(hipGetDevice(&device_id));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, device_id));

    fprintf(stderr, "=== empty_kernel launch-overhead microbenchmark ===\n");
    fprintf(stderr, "Device : %s (id=%d, %d CUs)\n", prop.name, device_id, prop.multiProcessorCount);
    fprintf(stderr, "Grid   : %d blocks x %d threads\n", num_blocks, block_size);

    hipStream_t stream = nullptr;
#if defined(__HIP_PLATFORM_AMD__)
    hipStream_t streams[8];
    if (stream_index) {
        if (!strstr(prop.name, "MI300X")) {
            fprintf(stderr, "stream_index requires MI300X\n");
            return EXIT_FAILURE;
        }
        // Force each queue to be established in order before the first
        // timed event. Never enqueue a primer on any of these streams.
        for (auto &item : streams) {
            HIP_CHECK(hipStreamCreateWithFlags(&item, hipStreamNonBlocking));
            HIP_CHECK(hipStreamSynchronize(item));
        }
        stream = streams[stream_index - 1];
    }
#endif
    auto launch = [&](int i) {
        if (sequence && sequence[i] == 'B')
            empty_kernel_b<<<dim3(num_blocks), dim3(block_size), 0, stream>>>();
        else
            empty_kernel<<<dim3(num_blocks), dim3(block_size), 0, stream>>>();
    };

    char params[192];
    if (launch_count == 1 && sync_each) {
        snprintf(params, sizeof(params), "\"num_blocks\":%d,\"block_size\":%d",
                 num_blocks, block_size);
    } else if (sequence) {
        snprintf(params, sizeof(params),
                 "\"num_blocks\":%d,\"block_size\":%d,\"sync_mode\":\"%s\",\"launch_sequence\":\"%s\"",
                 num_blocks, block_size, sync_mode, sequence);
    } else {
        snprintf(params, sizeof(params),
                 "\"num_blocks\":%d,\"block_size\":%d,\"launch_count\":%d,\"sync_mode\":\"%s\"",
                 num_blocks, block_size, launch_count, sync_mode);
    }
    if (stream_index) {
        const size_t used = strlen(params);
        snprintf(params + used, sizeof(params) - used, ",\"stream_index\":%d", stream_index);
    }

    bench_pass_warm();
    bench_timer_t timer;
    bench_timer_create(&timer);
    double total_gpu_ms = 0;
    if (sync_each) {
        bench_lap_t laps[MAX_LAUNCH_COUNT];
        for (int i = 0; i < launch_count; i++) {
            bench_lap_begin(&timer, stream);
            launch(i);
            laps[i] = bench_lap_end(&timer, stream);
        }
        for (int i = 0; i < launch_count; i++) {
            bench_emit_iter("empty_kernel", i, &laps[i], params);
            total_gpu_ms += laps[i].gpu_ms;
        }
    } else {
        bench_lap_begin(&timer, stream);
        for (int i = 0; i < launch_count; i++) {
            launch(i);
            HIP_CHECK(hipGetLastError());
        }
        const bench_lap_t lap = bench_lap_end(&timer, stream);
        bench_emit_iter("empty_kernel_sequence", 0, &lap, params);
        total_gpu_ms = lap.gpu_ms;
    }
    bench_timer_destroy(&timer);
#if defined(__HIP_PLATFORM_AMD__)
    if (stream_index)
        for (auto item : streams) HIP_CHECK(hipStreamDestroy(item));
#endif

    bench_emit_summary(total_gpu_ms);
    fprintf(stderr, "Total GPU time: %.3f ms\n", total_gpu_ms);

    fprintf(stderr, "\nDone.\n");
    return EXIT_SUCCESS;
}
