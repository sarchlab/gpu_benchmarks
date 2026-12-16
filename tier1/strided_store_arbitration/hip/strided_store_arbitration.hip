#include "../../../common_hip/bench_timing.h"
#include "layout.h"

#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <sstream>
#include <string>
#include <vector>

extern "C" const unsigned char _binary_strided_store_arbitration_hsaco_start[];
static constexpr char name[] = "strided_store_arbitration";

[[noreturn]] static void fail(const char *reason) {
    printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", reason);
    fprintf(stderr, "%s\n", reason);
    exit(EXIT_FAILURE);
}

static unsigned parameter(const char *key, std::initializer_list<unsigned> choices) {
    const char *value = getenv(key);
    if (!value) return *choices.begin();
    for (unsigned c : choices)
        if (std::to_string(c) == value) return c;
    fail((std::string("Unsupported value for ") + key).c_str());
}

static Placement parse_placement(const char *value) {
    if (strcmp(value, "one_group") == 0) return Placement::one_group;
    if (strcmp(value, "two_groups_one_cu") == 0) return Placement::two_groups_one_cu;
    if (strcmp(value, "two_groups_two_cus") == 0) return Placement::two_groups_two_cus;
    fail("Unsupported value for BENCH_PARAM_placement");
}

// A stream-mask bit is a logical CU selector. Observe the physical identity
// without executing the benchmark kernel or touching its data.
__global__ void store_arbitration_locate_cu(uint2 *location) {
    uint32_t hw, xcc;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc));
    if (threadIdx.x == 0) *location = make_uint2(hw, xcc);
}

static hipStream_t masked_stream(unsigned words, std::initializer_list<unsigned> bits) {
    std::vector<uint32_t> mask(words, 0);
    for (unsigned bit : bits) mask[bit / 32] |= 1u << (bit % 32);
    hipStream_t stream;
    BENCH_TIMING_CHECK(hipExtStreamCreateWithCUMask(&stream, words, mask.data()));
    return stream;
}

static hipStream_t select_stream(unsigned cu_count, Placement placement) {
    const unsigned words = (cu_count + 31) / 32;
    std::vector<uint32_t> available(words);
    BENCH_TIMING_CHECK(hipExtStreamGetCUMask(nullptr, words, available.data()));
    // Use the first discovered same-XCD pair in both two-group arms. With a
    // single available CU the one-CU control is still meaningful.
    struct Candidate { unsigned mask_bit, physical_cu; };
    std::map<unsigned, Candidate> first_on_xcd;
    uint2 *device_location;
    BENCH_TIMING_CHECK(hipMalloc(&device_location, sizeof(uint2)));
    unsigned first_bit = cu_count;
    for (unsigned bit = 0; bit < cu_count; ++bit) {
        if (!(available[bit / 32] & (1u << (bit % 32)))) continue;
        if (first_bit == cu_count) first_bit = bit;
        if (placement == Placement::one_group) break;
        hipStream_t probe = masked_stream(words, {bit});
        store_arbitration_locate_cu<<<1, 64, 0, probe>>>(device_location);
        BENCH_TIMING_CHECK(hipGetLastError());
        BENCH_TIMING_CHECK(hipStreamSynchronize(probe));
        uint2 id;
        BENCH_TIMING_CHECK(hipMemcpy(&id, device_location, sizeof(id), hipMemcpyDeviceToHost));
        BENCH_TIMING_CHECK(hipStreamDestroy(probe));
        const auto found = first_on_xcd.emplace(id.y, Candidate{bit, cu_on_xcd(id.x)});
        if (!found.second && found.first->second.physical_cu != cu_on_xcd(id.x)) {
            unsigned other = found.first->second.mask_bit;
            BENCH_TIMING_CHECK(hipFree(device_location));
            return placement == Placement::two_groups_one_cu
                       ? masked_stream(words, {other}) : masked_stream(words, {other, bit});
        }
    }
    BENCH_TIMING_CHECK(hipFree(device_location));
    if (first_bit == cu_count) fail("The active CU mask is empty");
    if (placement == Placement::two_groups_two_cus)
        fail("No two visible physical CUs were found on the same XCD");
    return masked_stream(words, {first_bit});
}

static std::string wave_json(const std::vector<WaveRecord> &records) {
    std::ostringstream os;
    os << '[';
    for (size_t i = 0; i < records.size(); ++i) {
        const auto &r = records[i];
        if (i) os << ',';
        os << "{\"hw_id\":" << r.hw_id << ",\"xcc_id\":" << r.xcc_id
           << ",\"begin_tick\":\"" << r.begin << "\",\"end_tick\":\"" << r.end << "\"}";
    }
    os << ']';
    return os.str();
}

int main() {
    const char *placement = getenv("BENCH_PARAM_placement");
    if (!placement) placement = "one_group";
    Layout layout{parse_placement(placement), parameter("BENCH_PARAM_num_waves", {8, 16}),
                  parameter("BENCH_PARAM_lane_stride_bytes", {128, 256, 1024}),
                  parameter("BENCH_PARAM_phase_lines", {0, 1, 2, 4})};
    unsigned writes = parameter("BENCH_PARAM_writes_per_lane", {1, 8, 64, 512});
    if (layout.groups() == 2 && (layout.waves != 16 || layout.phase == 4))
        fail("Two-workgroup placement requires 16 waves and phase_lines 0, 1 or 2");

    int device;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, device));
    if (strncmp(prop.gcnArchName, "gfx942", 6) ||
        (prop.gcnArchName[6] && prop.gcnArchName[6] != ':'))
        fail("strided_store_arbitration requires gfx942");
    hipStream_t stream = select_stream(prop.multiProcessorCount, layout.placement);
    hipModule_t module;
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, _binary_strided_store_arbitration_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, name));

    uint32_t *data;
    WaveRecord *records;
    BENCH_TIMING_CHECK(hipMalloc(&data, layout.bytes()));
    if (reinterpret_cast<uintptr_t>(data) % 128) fail("Unaligned store data allocation");
    BENCH_TIMING_CHECK(hipMalloc(&records, layout.waves * sizeof(*records)));
    BENCH_TIMING_CHECK(hipMemsetAsync(data, 0xff, layout.bytes(), stream));
    BENCH_TIMING_CHECK(hipMemsetAsync(records, 0, layout.waves * sizeof(*records), stream));
    BENCH_TIMING_CHECK(hipStreamSynchronize(stream));
    unsigned delta = layout.wave_delta(), shift = layout.group_shift(), per_group = layout.waves_per_group();
    void *args[] = {&data, &layout.stride, &delta, &writes, &per_group, &records, &shift};
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    bench_lap_begin(&timer, stream);
    BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, layout.groups(), 1, 1, per_group * 64, 1, 1,
                                              0, stream, args, nullptr));
    bench_lap_t lap = bench_lap_end(&timer, stream);
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        std::vector<uint32_t> readback(layout.bytes() / sizeof(uint32_t));
        std::vector<uint32_t> expected(readback.size(), UINT32_MAX);
        for (unsigned w = 0; w < layout.waves; ++w)
            for (unsigned lane = 0; lane < 64; ++lane)
                expected[layout.address(w, lane) / 4] = (lane << 16) + writes - 1;
        BENCH_TIMING_CHECK(hipMemcpy(readback.data(), data, layout.bytes(), hipMemcpyDeviceToHost));
        if (readback != expected) fail("Stored data or untouched padding differs from CPU reference");
    }

    std::vector<WaveRecord> observed(layout.waves);
    BENCH_TIMING_CHECK(hipMemcpy(observed.data(), records, layout.waves * sizeof(*records), hipMemcpyDeviceToHost));
    const std::string raw_waves = wave_json(observed);
    if (!observed_placement(layout, observed.data())) {
        fprintf(stderr, "Requested %s; observed waves: %s\n", placement, raw_waves.c_str());
        fail("Measured wave clocks or physical CU placement do not match the requested experiment");
    }
    const double overlap = all_wave_overlap(observed.data(), layout.waves);


    BENCH_TIMING_CHECK(hipFree(data));
    BENCH_TIMING_CHECK(hipFree(records));
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    BENCH_TIMING_CHECK(hipStreamDestroy(stream));
    std::ostringstream params;
    params << "\"placement\":\"" << placement << "\",\"num_waves\":" << layout.waves
           << ",\"lane_stride_bytes\":" << layout.stride << ",\"phase_lines\":" << layout.phase
           << ",\"writes_per_lane\":" << writes << ",\"num_blocks\":" << layout.groups()
           << ",\"threads_per_block\":" << per_group * 64
           << ",\"all_wave_overlap_fraction\":" << overlap
           << ",\"all_wave_overlap_at_least_70pct\":" << (overlap >= 0.70 ? "true" : "false")
           << ",\"wave_records\":" << raw_waves;
    bench_emit_iter(name, 0, &lap, params.str().c_str());
    bench_emit_summary(lap.gpu_ms);
}
