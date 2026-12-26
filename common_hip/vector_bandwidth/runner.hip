// The surrounding rocprofv3 process timestamps target dispatches. This program
// launches and verifies one case per stdin row; it never synthesizes a GPU time.
#include "../cdna_arch.h"
#include "../bench_timing.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct Case {
    std::string op;
    unsigned variant, waves, layout, count;
};

static unsigned number(const std::string &s) {
    size_t pos;
    auto n = std::stoul(s, &pos);
    if (pos != s.size() || n > UINT32_MAX)
        throw std::runtime_error("invalid unsigned parameter");
    return static_cast<unsigned>(n);
}

static bool allowed(unsigned value, std::initializer_list<unsigned> choices) {
    return std::find(choices.begin(), choices.end(), value) != choices.end();
}

static Case parse(const std::string &line, bool wide) {
    std::istringstream in(line);
    std::string op, variant, waves, layout, count, extra;
    if (!(in >> op >> variant >> waves >> layout >> count) || (in >> extra))
        throw std::runtime_error("expected OP VARIANT WAVES LAYOUT COUNT");
    Case c{op, number(variant), number(waves), 0, number(count)};
    if ((op != "read" && op != "write") || !allowed(c.waves, {1, 2, 4, 8, 16}))
        throw std::runtime_error("invalid operation or wave count");
    if (wide) {
        c.layout = number(layout);
        if (!allowed(c.variant, {1, 2, 3, 4, 8}) || !allowed(c.layout, {4 * c.variant, 32, 128}) ||
            !allowed(c.count, {1, 8, 64, 512}))
            throw std::runtime_error("invalid width case");
    } else {
        if (layout == "per_group")
            c.layout = 32768 / c.waves;
        else if (layout == "per_wave")
            c.layout = 32768;
        else
            throw std::runtime_error("invalid footprint");
        if (!allowed(c.variant, {0, 1, 4, 8, 16, 32}) || !allowed(c.count, {64, 128, 256, 512}))
            throw std::runtime_error("invalid sustained case");
    }
    return c;
}

static std::string symbol(const Case &c, bool wide) {
    if (!wide)
        return "sustained_" + c.op + "_k" + std::to_string(c.variant);
    return "wide_" + c.op + "_" + (c.variant == 8 ? "2x4" : "x" + std::to_string(c.variant));
}

static uint32_t input_word(size_t i) { return 0x9e3779b9u ^ static_cast<uint32_t>(i); }

static void run(const Case &c, bool wide, hipFunction_t kernel) {
    const unsigned threads = c.waves * 64;
    const bool read = c.op == "read";
    const size_t words = wide ? 63 * c.layout / 4 + c.variant : c.waves * c.layout / 4;
    // Guards immediately follow both allocations' usable ranges.
    const uint32_t guard = 0xbaadf00d, sentinel = UINT32_MAX;
    std::vector<uint32_t> data(words + 1, sentinel), output(threads + 1);
    if (read)
        for (size_t i = 0; i < words; ++i)
            data[i] = input_word(i);
    data.back() = output.back() = guard;
    uint32_t *gpu_data, *gpu_output;
    BENCH_WARMUP_CHECK(hipMalloc(&gpu_data, data.size() * 4));
    BENCH_WARMUP_CHECK(hipMalloc(&gpu_output, output.size() * 4));
    BENCH_WARMUP_CHECK(hipMemcpy(gpu_data, data.data(), data.size() * 4, hipMemcpyHostToDevice));
    BENCH_WARMUP_CHECK(
        hipMemcpy(gpu_output, output.data(), output.size() * 4, hipMemcpyHostToDevice));
    if (bench_vector_add_warmup())
        bench_warmer_run();
    unsigned layout = c.layout, count = c.count;
    void *args[] = {&gpu_data, &gpu_output, &layout, &count};
    BENCH_WARMUP_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, threads, 1, 1, 0, 0, args, nullptr));
    BENCH_WARMUP_CHECK(hipDeviceSynchronize());

    if (bench_cpu_verify()) {
        if (read) {
            for (unsigned tid = 0; tid < threads; ++tid) {
                const unsigned lane = tid % 64;
                uint32_t expected = 0;
                if (wide) {
                    const unsigned i = lane * c.layout / 4;
                    expected = c.count * data[i];
                    for (unsigned j = 1; j < c.variant; ++j)
                        expected += data[i + j];
                } else {
                    for (unsigned slot = 0; slot < 32; ++slot) {
                        const unsigned i =
                            ((tid / 64) * c.layout + (slot * 1024) % c.layout) / 4 + lane * 4;
                        for (unsigned j = 0; j < 4; ++j) {
                            if ((slot == 0 && j >= 2) || (slot == 31 && j < 2))
                                continue;
                            expected += data[i + j];
                        }
                    }
                }
                output[tid] = expected;
            }
        } else if (wide) {
            for (unsigned lane = 0; lane < 64; ++lane)
                for (unsigned j = 0; j < c.variant; ++j)
                    data[lane * c.layout / 4 + j] = (lane << 16) + j;
        } else {
            for (size_t i = 0; i < words; ++i) {
                const unsigned wave = i / (c.layout / 4), lane = (i / 4) % 64;
                data[i] = ((wave * 64 + lane) << 8) + (i % 4);
            }
        }
        for (const auto &range :
             {std::make_pair(gpu_data, &data), std::make_pair(gpu_output, &output)}) {
            const auto &expected = *range.second;
            std::vector<uint32_t> actual(expected.size());
            BENCH_WARMUP_CHECK(
                hipMemcpy(actual.data(), range.first, actual.size() * 4, hipMemcpyDeviceToHost));
            auto mismatch = std::mismatch(expected.begin(), expected.end(), actual.begin());
            if (mismatch.first != expected.end())
                throw std::runtime_error(std::string(range.first == gpu_data ? "data" : "checksum") +
                                         " mismatch at word " +
                                         std::to_string(mismatch.first - expected.begin()));
        }
    }
    BENCH_WARMUP_CHECK(hipFree(gpu_output));
    BENCH_WARMUP_CHECK(hipFree(gpu_data));
}

int main(int argc, char **argv) {
    try {
        if (argc != 2 || (strcmp(argv[1], "wide_memory") && strcmp(argv[1], "sustained_memory")))
            throw std::runtime_error("expected benchmark name");
        const bool wide = !strcmp(argv[1], "wide_memory");
        hipDeviceProp_t props{};
        BENCH_WARMUP_CHECK(hipGetDeviceProperties(&props, 0));
        if (!bench_cdna_arch(props.gcnArchName))
            throw std::runtime_error("requires gfx942 or gfx950");
        std::map<std::string, std::pair<hipModule_t, hipFunction_t>> kernels;
        std::string line;
        unsigned row = 0;
        while (std::getline(std::cin, line)) {
            const Case c = parse(line, wide);
            const std::string k = symbol(c, wide);
            if (!kernels.count(k)) {
                auto &entry = kernels[k];
                BENCH_WARMUP_CHECK(hipModuleLoad(&entry.first, (k + ".hsaco").c_str()));
                BENCH_WARMUP_CHECK(hipModuleGetFunction(&entry.second, entry.first, k.c_str()));
            }
            run(c, wide, kernels.at(k).second);
            std::cout << "OK " << row++ << " " << k << " " << line << std::endl;
        }
        if (!row)
            throw std::runtime_error("empty case list");
        for (const auto &e : kernels)
            BENCH_WARMUP_CHECK(hipModuleUnload(e.second.first));
    } catch (const std::exception &e) {
        std::cerr << "vector bandwidth: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
}
