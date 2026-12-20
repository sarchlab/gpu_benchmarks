#pragma once

#include "gfx942_diagnostic.h"

namespace diagnostic {
constexpr u32 seed = 1 << 20;
constexpr u32 words = 4096;

struct ScalarCase {
    u32 iterations, blocks, sectors;
    std::string operation;
    u32 start = 0, spacing = 1, spread = 1;

    // A missing initializing store must be observable, even before any load.
    u32 host_word() const { return seed + (operation == "poll_store"); }

    u32 index(u32 id) const {
        return (start + ((id / 16) % sectors) * spacing) * 16 + spread * (id % 16);
    }

    void verify(u32 *data, u32 *out) const {
        auto observed = readback(out, 2 * blocks);
        auto memory = readback(data, words);
        std::vector<uint64_t> visits(words), sums(words);
        for (u32 id = 0; id < blocks; ++id) {
            const u32 idx = index(id);
            if (observed[2 * id] != idx) fail("wrong counter address");
            visits[idx] += iterations;
            sums[idx] += observed[2 * id + 1];
        }
        // Return order is unspecified. Check the sum of the whole arithmetic
        // progression for each counter, including every inactive word.
        const bool updates = operation == "service_dec" || operation == "service_add";
        for (u32 i = 0; i < words; ++i) {
            const auto n = visits[i];
            const u32 initial = n ? seed - (operation == "poll_dec") : host_word();
            auto final = initial - (updates ? n : 0);
            auto expected = updates ? n * (initial + final + 1) / 2 : n * initial;
            if (memory[i] != final || sums[i] != expected)
                fail("incorrect counter or returned values at dword " + std::to_string(i));
        }
    }

    double measure(hipModule_t module, Parameters &params) {
        if (start + (sectors - 1) * spacing >= words / 16)
            fail("sector placement exceeds counter allocation");
        u32 *data;
        BENCH_TIMING_CHECK(hipMalloc(&data, words * sizeof(u32)));
        if (reinterpret_cast<uintptr_t>(data) % 4096) fail("counter base is not 4 KiB aligned");
        std::vector<u32> input(words, host_word());
        BENCH_TIMING_CHECK(hipMemcpy(data, input.data(), words * sizeof(u32), hipMemcpyHostToDevice));
        auto out = output<u32>(2 * blocks);
        u32 reciprocal = (65536 + sectors - 1) / sectors;
        void *args[] = {&data, &out, &iterations, &sectors, &start, &spacing, &spread, &reciprocal};
        double ms = launch(module, operation, params, blocks, 64, args);
        if (bench_cpu_verify()) verify(data, out);
        BENCH_TIMING_CHECK(hipFree(out));
        BENCH_TIMING_CHECK(hipFree(data));
        return ms;
    }
};
} // namespace diagnostic
