#pragma once

#include "bench_timing.h"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <initializer_list>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace diagnostic {
using u32 = uint32_t;

[[noreturn]] inline void fail(const std::string &reason) {
    std::cerr << reason << '\n';
    std::exit(EXIT_FAILURE);
}

// Normal invocations read the suite environment. The collector supplies one
// full set of space-separated values per line in manifest parameter order.
class Parameters {
    std::istringstream row;
    bool batch;
    std::string json;

    std::string read(const std::string &name, const std::string &fallback) {
        if (batch) {
            std::string value;
            if (!(row >> value)) fail("missing " + name);
            return value;
        }
        auto value = std::getenv(("BENCH_PARAM_" + name).c_str());
        return value ? value : fallback;
    }

    void record(const std::string &name, const std::string &encoded) {
        json += "\"" + name + "\":" + encoded + ",";
    }

public:
    explicit Parameters(const std::string *line)
        : row(line ? *line : ""), batch(line != nullptr) {}

    u32 number(const std::string &name, u32 fallback, u32 low, u32 high) {
        auto s = read(name, std::to_string(fallback));
        u32 v;
        auto end = s.data() + s.size();
        auto parsed = std::from_chars(s.data(), end, v);
        if (parsed.ec != std::errc{} || parsed.ptr != end || v < low || v > high)
            fail("invalid " + name);
        record(name, std::to_string(v));
        return v;
    }

    std::string choice(const std::string &name, std::initializer_list<std::string> choices) {
        auto s = read(name, *choices.begin());
        if (std::find(choices.begin(), choices.end(), s) == choices.end())
            fail("invalid " + name);
        record(name, "\"" + s + "\"");
        return s;
    }

    std::string finish() {
        std::string extra;
        if (batch && row >> extra) fail("unexpected extra parameter");
        return json + "\"verification\":\"" + bench_verification_label("full_cpu_v1") + "\"";
    }
};

inline double launch(hipModule_t module, const std::string &symbol, Parameters &params,
                     u32 blocks, u32 threads, void **args) {
    hipFunction_t kernel;
    BENCH_TIMING_CHECK(hipModuleGetFunction(&kernel, module, symbol.c_str()));
    auto json = params.finish();
    return bench_run_once(symbol.c_str(), json.c_str(), [&]() {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1,
                                               0, nullptr, args, nullptr));
    });
}

template <typename T> T *output(size_t count) {
    T *ptr;
    BENCH_TIMING_CHECK(hipMalloc(&ptr, count * sizeof(T)));
    BENCH_TIMING_CHECK(hipMemset(ptr, 0xff, count * sizeof(T)));
    return ptr;
}

template <typename T> std::vector<T> readback(T *ptr, size_t count) {
    std::vector<T> result(count);
    BENCH_TIMING_CHECK(hipMemcpy(result.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
    return result;
}

inline int run(int argc, char **argv, const unsigned char *image,
               double (*measure)(hipModule_t, Parameters &), bool allow_batch = true) {
    const bool batch = allow_batch && argc == 3 && !std::strcmp(argv[1], "--batch");
    if (!batch && argc != 1) fail("unexpected argument");
    std::ifstream input;
    if (batch) {
        if (setenv("BENCH_PARAM_vector_add_warmup", "false", 0)) fail("cannot set batch default");
        input.open(argv[2]);
    }
    hipDeviceProp_t prop{};
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx942", 6) || prop.warpSize != 64)
        fail("expected gfx942 with 64 lanes");
    hipModule_t module;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, image));
    std::string line;
    size_t count = 0;
    do {
        if (batch && !std::getline(input, line)) break;
        Parameters params(batch ? &line : nullptr);
        bench_emit_summary(measure(module, params));
        ++count;
    } while (batch);
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    if (!count || input.bad()) fail("invalid batch");
    return EXIT_SUCCESS;
}
} // namespace diagnostic
