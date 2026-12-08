#include "../bench_timing.h"
#include "layout.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" const unsigned char BLOB[];
using cu_issue::Case;

static std::string param(const char *key, const char *fallback)
{
    const auto name = std::string("BENCH_PARAM_") + key;
    const char *value = std::getenv(name.c_str());
    return value ? value : fallback;
}

static Case config()
{
    using cu_issue::number;
    using cu_issue::one_of;
    Case c;
    c.family = FAMILY;
    if (c.family == "cu_grid") {
        c.groups = number(param("workgroups", "1"), {1,8,32,64,128,256,512,1024,4096,8192});
        c.waves = 4;
        c.program = param("program", "empty");
        if (!one_of(c.program, {"empty", "control_read", "control_write"}))
            throw std::invalid_argument("unsupported CU grid program");
        return c;
    }
    c.rounds = number(param("rounds","8"), {8,16,32,64});
    if (c.family == "cu_loop") {
        c.waves = number(param("waves_per_group","1"), {1,4,16});
        c.program = param("program","loop_only");
        if (!one_of(c.program, {"loop_only","compare_branch","index_serial_k1","index_serial_k4",
                                "index_independent_k4","index_serial_k16","index_independent_k16",
                                "address_serial_k4","address_independent_k4","address_serial_k16",
                                "address_independent_k16"}))
            throw std::invalid_argument("unsupported CU loop program");
        const auto suffix = c.program.rfind("_k");
        if (suffix != std::string::npos) c.k = number(c.program.substr(suffix+2), {1,4,16});
        return c;
    }
    c.program = param("operation","read");
    if (!one_of(c.program, {"read","write","control_read","control_write"}))
        throw std::invalid_argument("unsupported VMEM operation");
    c.pattern = param("pattern","reuse");
    if (!one_of(c.pattern, {"reuse","rotate"})) throw std::invalid_argument("unsupported VMEM pattern");
    c.shape = param("shape","k1_g1");
    cu_issue::parse_shape(c);
    if (c.pattern == "rotate") {
        c.instruction_stride = 128;
        c.group_stride = 8192;
    }
    return c;
}

static int run(Case c)
{
    int device;
    hipDeviceProp_t prop;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx942", 6) != 0 ||
        (prop.gcnArchName[6] != 0 && prop.gcnArchName[6] != ':'))
        throw std::runtime_error("CU issue benchmarks require gfx942");
    hipModule_t module;
    hipFunction_t kernel;
    const auto symbol = c.symbol();
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, BLOB));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, symbol.c_str()));

    std::vector<uint32_t> data(c.data_words(), cu_issue::untouched);
    std::vector<uint32_t> expected(data);
    if (c.family == "cu_vmem" && c.read()) {
        for (uint32_t i = 0; i < data.size(); ++i) data[i] = i * 4;
        expected = data;
    }
    std::vector<uint32_t> status(c.status_words(), cu_issue::untouched);
    uint32_t *d_data, *d_status;
    BENCH_TIMING_CHECK(hipMalloc(&d_data, data.size() * 4));
    BENCH_TIMING_CHECK(hipMalloc(&d_status, status.size() * 4));
    if ((reinterpret_cast<uintptr_t>(d_data) | reinterpret_cast<uintptr_t>(d_status)) % 128 != 0)
        throw std::runtime_error("buffers require 128-byte alignment");
    BENCH_TIMING_CHECK(hipMemcpy(d_data, data.data(), data.size() * 4, hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemcpy(d_status, status.data(), status.size() * 4, hipMemcpyHostToDevice));

    void *args[] = {&d_data,&d_status,&c.rounds,&c.instruction_stride,&c.group_stride};
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    const auto lap = bench_time_op(&timer, [&]() {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, c.groups, 1, 1, c.waves*64, 1, 1, 0, 0, args, nullptr));
    });
    bench_timer_destroy(&timer);

    if (bench_cpu_verify()) {
        if (c.family == "cu_vmem" && c.program == "write") {
            for (uint32_t g = 0; g < c.groups; ++g) {
                for (uint32_t r = 0; r < c.rounds; ++r) {
                    const uint32_t start = (r * c.group_stride) % cu_issue::ring_bytes;
                    for (uint32_t j = 0; j < c.k; ++j) {
                        expected[(g * cu_issue::ring_bytes + start + j*c.instruction_stride)/4] = r+1;
                    }
                }
            }
        }
        BENCH_TIMING_CHECK(hipMemcpy(data.data(), d_data, data.size() * 4, hipMemcpyDeviceToHost));
        BENCH_TIMING_CHECK(hipMemcpy(status.data(), d_status, status.size() * 4, hipMemcpyDeviceToHost));
        if (data != expected) throw std::runtime_error("payload verification failed");
        for (uint32_t i=0; i<status.size(); ++i) {
            const auto word = i%32 < c.waves ? c.wave_result(i/32,i%32) : cu_issue::untouched;
            if (status[i] != word) throw std::runtime_error("wave result or padding verification failed");
        }
    }
    BENCH_TIMING_CHECK(hipFree(d_status));
    BENCH_TIMING_CHECK(hipFree(d_data));
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    char dimensions[400];
    if (c.family == "cu_vmem") {
        std::snprintf(dimensions, sizeof(dimensions), "\"operation\":\"%s\",\"shape\":\"%s\",\"pattern\":\"%s\",",
                      c.program.c_str(), c.shape.c_str(), c.pattern.c_str());
    } else {
        std::snprintf(dimensions, sizeof(dimensions), "\"program\":\"%s\",", c.program.c_str());
    }
    char params[640];
    std::snprintf(params, sizeof(params),
                  "%s\"rounds\":%u,\"workgroups\":%u,\"waves_per_group\":%u,\"ops_per_group\":%u",
                  dimensions, c.program == "empty" ? 0u : c.rounds, c.groups, c.waves,
                  c.family == "cu_grid" && c.program != "empty" ? 4u : c.k);
    bench_emit_iter(symbol.c_str(), 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
    return 0;
}

int main()
{
    try {
        return run(config());
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        std::printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"CU issue run failed\"}\n");
        return 1;
    }
}
