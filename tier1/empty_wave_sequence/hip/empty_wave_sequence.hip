// One long sequence of single-wave empty dispatches on MI300X.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../../common_hip/bench_timing.h"

// check-isa verifies the entry instruction in the final executable.
extern "C" __global__ void empty_wave() {}

static void save_timings(const char *path, const std::vector<bench_lap_t> &laps,
                         int launches_per_lap)
{
    FILE *file = std::fopen(path, "wx");
    if (!file) {
        std::perror(path);
        std::exit(EXIT_FAILURE);
    }
    std::fprintf(file, "first_launch,last_launch,event_ms,host_ms\n");
    int first = 1;
    for (const auto &lap : laps) {
        std::fprintf(file, "%d,%d,%.9f,%.9f\n", first, first + launches_per_lap - 1,
                     lap.gpu_ms, lap.host_ms);
        first += launches_per_lap;
    }
    const bool failed = std::ferror(file);
    if (std::fclose(file) || failed) {
        std::fprintf(stderr, "Failed to write %s\n", path);
        std::exit(EXIT_FAILURE);
    }
}

int main(int argc, char **argv)
{
    if (argc != 1 && (argc != 3 || std::strcmp(argv[1], "--timings-csv") || !*argv[2])) {
        std::fprintf(stderr, "Usage: %s [--timings-csv PATH]\n", argv[0]);
        return EXIT_FAILURE;
    }
    int count = 16384;
    if (const char *value = std::getenv("BENCH_PARAM_launch_count")) {
        const long n = std::strtol(value, nullptr, 10);
        // Bound the per-launch timing buffer to 16 MiB.
        if (n < 1 || n > 1048576 || value[std::strspn(value, "0123456789")]) {
            std::fprintf(stderr, "launch_count must be 1 through 1048576\n");
            return EXIT_FAILURE;
        }
        count = static_cast<int>(n);
    }
    const char *mode = std::getenv("BENCH_PARAM_sync_mode");
    if (!mode) mode = "each";
    const bool each = !std::strcmp(mode, "each");
    if (!each && std::strcmp(mode, "end")) {
        std::fprintf(stderr, "sync_mode must be each or end\n");
        return EXIT_FAILURE;
    }

    int device;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx942", 6) ||
        (prop.gcnArchName[6] && prop.gcnArchName[6] != ':') || prop.warpSize != 64) {
        std::fprintf(stderr, "empty_wave_sequence requires gfx942 with wave64\n");
        return EXIT_FAILURE;
    }

    // Reserve the same timing storage with and without CSV output. In end mode
    // there are no intermediate events, synchronizations or timer reads.
    const int launches_per_lap = each ? 1 : count;
    std::vector<bench_lap_t> laps(each ? count : 1);
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    for (auto &lap : laps) {
        lap = bench_time_op(&timer, [&]() {
            for (int i = 0; i < launches_per_lap; ++i) {
                empty_wave<<<1, 64>>>();
                // bench_time_op checks the final launch before recording stop.
                if (i + 1 < launches_per_lap)
                    BENCH_TIMING_CHECK(hipGetLastError());
            }
        });
    }
    bench_timer_destroy(&timer);

    if (argc == 3) save_timings(argv[2], laps, launches_per_lap);
    bench_lap_t total{};
    for (const auto &lap : laps) bench_lap_add(&total, lap);
    char params[192];
    std::snprintf(params, sizeof(params),
                  "\"num_blocks\":1,\"block_size\":64,\"launch_count\":%d,"
                  "\"sync_mode\":\"%s\",\"vector_add_warmup\":\"%s\"",
                  count, mode, bench_vector_add_warmup() ? "true" : "false");
    bench_emit_iter("empty_wave", 0, &total, params);
    bench_emit_summary(total.gpu_ms);
    return EXIT_SUCCESS;
}
