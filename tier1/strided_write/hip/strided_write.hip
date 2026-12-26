#include "../../../common_hip/cdna_arch.h"
#include "../../../common_hip/bench_timing.h"
#include "../../../common_hip/strided_lines.h"
#include "../../../common_hip/strided_page.h"

#include "store_layout.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

extern "C" const unsigned char _binary_strided_write_hsaco_start[];
extern "C" const unsigned char _binary_strided_write_nt_hsaco_start[];

static constexpr char kernel_name[] = "strided_store";

[[noreturn]] static void fail(const char *message)
{
    printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", message);
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static uint32_t parameter(const char *name, uint32_t fallback,
                          std::initializer_list<uint32_t> allowed)
{
    const char *value = getenv(name);
    if (!value) return fallback;
    for (uint32_t choice : allowed) {
        if (std::to_string(choice) == value) return choice;
    }
    fail((std::string("Unsupported value for ") + name).c_str());
}

static uint32_t stride_parameter(bool page, bool lines)
{
    const char *value = getenv("BENCH_PARAM_lane_stride_bytes");
    if (!value) return page ? 524288 : lines ? 128 : 4;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    const bool valid = lines ? strided_lines::valid_stride(parsed) :
                       page ? strided_page::valid_stride(parsed) : supported_stride(parsed);
    if (end == value || *end != '\0' || !valid || std::to_string(parsed) != value) {
        fail("Unsupported value for BENCH_PARAM_lane_stride_bytes");
    }
    return static_cast<uint32_t>(parsed);
}

static bool setting(const char *name, const char *default_value, const char *other)
{
    const char *value = getenv(name);
    if (!value || strcmp(value, default_value) == 0) return false;
    if (strcmp(value, other) == 0) return true;
    fail((std::string(name) + " must be " + default_value + " or " + other).c_str());
}

#include "../../../common_hip/strided_tile.h"

extern "C" const unsigned char _binary_strided_write_tile_hsaco_start[];
extern "C" const unsigned char _binary_strided_write_tile_interleave_hsaco_start[];

int main()
{
    const uint32_t waves = parameter("BENCH_PARAM_num_waves", 1, {1, 2, 4, 8, 16});
    const bool nt = setting("BENCH_PARAM_cache_policy", "T", "NT");
    const bool private_waves = setting("BENCH_PARAM_wave_layout", "shared", "private");
    const bool tile = tile_sweep();
    const bool lines = strided_lines::enabled();
    const bool page = !tile && !lines && setting("BENCH_PARAM_sweep", "bytes", "page");
    uint32_t stride = stride_parameter(page, lines);
    uint32_t count = parameter("BENCH_PARAM_writes_per_lane", 512, {1, 8, 64, 512});
    if (lines && private_waves) fail("Cache-line sweep requires shared waves");
    if (page && (!private_waves || (count != 64 && count != 512)))
        fail("Page sweep requires private waves and 64 or 512 writes");
    parameter("BENCH_PARAM_num_blocks", 1, {1});
    const unsigned threads = wave_size * waves;
    const StoreLayout layout{stride, waves, private_waves};
    const auto t = parse_tile(tile, waves, stride, !private_waves, !nt);
    uint32_t pitch = tile ? (private_waves ? t.pitch() : 0) : layout.pitch();

    int device;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties;
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&properties, device));
    const char *arch = properties.gcnArchName;
    if (!bench_cdna_arch(arch)) {
        fprintf(stderr, "Detected architecture %s\n", arch);
        fail("strided_write requires gfx942 or gfx950");
    }

    hipModule_t module;
    hipFunction_t kernel;
    const void *code = nt ? _binary_strided_write_nt_hsaco_start : _binary_strided_write_hsaco_start;
    if (tile) code = t.interleave ? _binary_strided_write_tile_interleave_hsaco_start
                                  : _binary_strided_write_tile_hsaco_start;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, code));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, kernel_name));

    uint8_t *allocation;
    const size_t bytes = tile ? (waves - 1) * pitch + t.span() : layout.bytes();
    BENCH_TIMING_CHECK(hipMalloc(&allocation, bytes + (page ? strided_page::padding : 0)));
    uint8_t *d_data = page ? strided_page::align(allocation) : allocation;
    if (reinterpret_cast<uintptr_t>(d_data) % line_bytes != 0) fail("Data base must be 128-byte aligned");

    BENCH_TIMING_CHECK(hipMemset(d_data, 0xff, bytes));

    uint32_t step = tile ? t.row_stride : stride;
    uint32_t shift = tile ? t.shift() : 0;
    void *args[] = {&d_data, &step, &pitch, &count, &shift};
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    const bench_lap_t lap = bench_time_op(&timer, [&]() {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, threads, 1, 1, 0, 0,
                                                 args, nullptr));
    });
    bench_timer_destroy(&timer);

    // Every dword of the allocation: the stored ones and the fill around them.
    std::vector<uint32_t> words(bytes / store_bytes);
    if (bench_cpu_verify()) {
        BENCH_TIMING_CHECK(hipMemcpy(words.data(), d_data, bytes, hipMemcpyDeviceToHost));
        ptrdiff_t wrong = -1;
        if (tile) {
            std::vector<uint32_t> expected(words.size(), fill_word);
            for (unsigned i = 0; i < threads; ++i)
                expected[t.offset(i, pitch) / store_bytes] = stored_value(i % wave_size, count - 1);
            for (size_t i = 0; i < words.size(); ++i)
                if (expected[i] != words[i]) { wrong = i; break; }
        } else {
            wrong = first_wrong_word(layout, count, words.data());
        }
        if (wrong >= 0) {
            fprintf(stderr, "Byte offset %td holds 0x%08x\n", wrong * ptrdiff_t(store_bytes), words[wrong]);
            fail("Memory contents differ from the CPU reference");
        }
    }

    BENCH_TIMING_CHECK(hipFree(allocation));
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    char params[512];
    snprintf(params, sizeof(params),
             "\"num_waves\":%u,\"lane_stride_bytes\":%u,\"writes_per_lane\":%u,"
             "\"wave_layout\":\"%s\",\"cache_policy\":\"%s\",\"wave_pitch_bytes\":%u,"
             "\"store_width_bytes\":4,\"cache_entry\":\"unprimed\","
             "\"num_blocks\":1,\"threads_per_block\":%u,"
             "\"verification\":\"%s\"%s",
             waves, stride, count, private_waves ? "private" : "shared", nt ? "NT" : "T", pitch,
             threads, bench_verification_label("full_cpu_v1"),
             tile ? t.metadata().c_str() : lines ? ",\"sweep\":\"cache_lines\"" :
             page ? ",\"sweep\":\"page\"" : "");
    bench_emit_iter(kernel_name, 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
