#include "../../../common_hip/bench_timing.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

extern "C" const unsigned char _binary_xcd_line_handoff_hsaco_start[];
extern "C" const unsigned char _binary_xcd_line_handoff_diag_hsaco_start[];

constexpr unsigned groups = 512, lanes = 64, threads = groups * lanes;
constexpr uint32_t pattern = 0x9e3779b9u;

[[noreturn]] static void fail(const char *message)
{
    fprintf(stderr, "%s\n", message);
    printf("{\"type\":\"error\",\"severity\":\"fatal\",\"message\":\"%s\"}\n", message);
    exit(EXIT_FAILURE);
}

static uint32_t number(const char *name, std::initializer_list<uint32_t> choices)
{
    const char *value = getenv(name);
    if (!value) return *choices.begin();
    for (uint32_t choice : choices)
        if (std::to_string(choice) == value) return choice;
    fail((std::string("Unsupported ") + name).c_str());
}

static bool option(const char *name, const char *first, const char *second)
{
    const char *value = getenv(name);
    if (!value || strcmp(value, first) == 0) return false;
    if (strcmp(value, second) == 0) return true;
    fail((std::string("Unsupported ") + name).c_str());
}

#include "block_handoff.h"

int main()
{
    if (option("BENCH_PARAM_pattern", "line_handoff", "block_handoff"))
        return block_handoff();
    number("BENCH_PARAM_rotation", {0});
    number("BENCH_PARAM_bytes_per_wave", {4096});
    const char *producer_op = getenv("BENCH_PARAM_producer_op");
    if (producer_op && strcmp(producer_op, "write")) fail("Unsupported BENCH_PARAM_producer_op");
    const unsigned kib = number("BENCH_PARAM_payload_kib",
        {512,1024,4096,16384,32768,65536,131072,196608,229376,262144,294912,327680,393216});
    const unsigned writers = number("BENCH_PARAM_writers_per_line", {1,2,4});
    const bool other = option("BENCH_PARAM_consumer_buffer", "same", "other");
    const bool rmw = option("BENCH_PARAM_consumer_op", "read", "read_write");
    const char *consumer_name = rmw ? "xcd_line_consumer_rmw" : "xcd_line_consumer";
    const bool diagnostic = option("XCD_HANDOFF_DIAGNOSTIC", "0", "1");
    unsigned tiles = kib / 512, mask = writers - 1;
    const size_t bytes = size_t(kib) * 1024;
    int device;
    hipDeviceProp_t props;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&props, device));
    if (strncmp(props.gcnArchName, "gfx942", 6) != 0 ||
        (props.gcnArchName[6] && props.gcnArchName[6] != ':'))
        fail("xcd_line_handoff requires gfx942");

    hipModule_t module;
    hipFunction_t produce, consume;
    const char *producer_name = diagnostic ? "xcd_line_producer_diag" : "xcd_line_producer";
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, diagnostic ?
        _binary_xcd_line_handoff_diag_hsaco_start : _binary_xcd_line_handoff_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&produce, module, producer_name));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&consume, module, consumer_name));
    uint32_t *data, *control, *sums, *placement = nullptr;
    BENCH_TIMING_CHECK(hipMalloc(&data, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&control, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&sums, threads * sizeof(uint32_t)));
    if ((reinterpret_cast<uintptr_t>(data) | reinterpret_cast<uintptr_t>(control)) & 127)
        fail("Payloads must be 128-byte aligned");
    std::vector<uint32_t> words(bytes / sizeof(uint32_t));
    for (uint32_t i = 0; i < words.size(); ++i) words[i] = i ^ pattern ^ 1u;
    BENCH_TIMING_CHECK(hipMemcpy(data, words.data(), bytes, hipMemcpyHostToDevice));
    for (uint32_t &word : words) word ^= 1u;
    BENCH_TIMING_CHECK(hipMemcpy(control, words.data(), bytes, hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemset(sums, 0xff, threads * sizeof(uint32_t)));
    if (diagnostic) {
        BENCH_TIMING_CHECK(hipMalloc(&placement, groups * 2 * sizeof(uint32_t)));
        BENCH_TIMING_CHECK(hipMemset(placement, 0xff, groups * 2 * sizeof(uint32_t)));
    }
    uint32_t *input = other ? control : data;
    void *producer_args[] = {&data, &tiles, &mask, &placement};
    void *consumer_args[] = {&input, &sums, &tiles};
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    const auto producer = bench_time_op(&timer, [&] {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(produce, groups, 1, 1, lanes, 1, 1,
                                                0, nullptr, producer_args, nullptr));
    });
    const auto consumer = bench_time_op(&timer, [&] {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(consume, groups, 1, 1, lanes, 1, 1,
                                                0, nullptr, consumer_args, nullptr));
    });
    bench_timer_destroy(&timer);

    // All copies follow the timed pair. Lane sums always use pre-update data.
    if (bench_cpu_verify()) {
        std::vector<uint32_t> actual(threads), expected(threads);
        BENCH_TIMING_CHECK(hipMemcpy(words.data(), data, bytes, hipMemcpyDeviceToHost));
        BENCH_TIMING_CHECK(hipMemcpy(actual.data(), sums, threads * sizeof(uint32_t), hipMemcpyDeviceToHost));
        for (uint32_t i = 0; i < words.size(); ++i) {
            const uint32_t value = i ^ pattern;
            if (words[i] != value + uint32_t(rmw && !other)) fail("Producer allocation differs from reference");
            expected[i % threads] += value;
        }
        if (rmw) {
            BENCH_TIMING_CHECK(hipMemcpy(words.data(), control, bytes, hipMemcpyDeviceToHost));
            for (uint32_t i = 0; i < words.size(); ++i)
                if (words[i] != (i ^ pattern) + uint32_t(other)) fail("Control allocation differs from reference");
        }
        if (actual != expected) fail("Consumer lane checksum differs from reference");
    }
    if (diagnostic) {
        std::vector<uint32_t> ids(groups * 2);
        BENCH_TIMING_CHECK(hipMemcpy(ids.data(), placement, ids.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
        for (unsigned w = 0; w < groups; ++w) {
            if (ids[2*w+1] >= 8) fail("Missing or invalid MI300X XCC ID");
            printf("placement,%u,%u\n", w, ids[2*w+1]);
            printf("hw_id,%u,%u\n", w, ids[2*w]);
        }
        BENCH_TIMING_CHECK(hipFree(placement));
    }
    BENCH_TIMING_CHECK(hipFree(data));
    BENCH_TIMING_CHECK(hipFree(control));
    BENCH_TIMING_CHECK(hipFree(sums));
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    char params[384];
    snprintf(params, sizeof(params),
        "\"pattern\":\"line_handoff\",\"producer_op\":\"write\",\"rotation\":0,\"bytes_per_wave\":4096,"
        "\"payload_kib\":%u,\"writers_per_line\":%u,\"consumer_buffer\":\"%s\","
        "\"consumer_op\":\"%s\",\"num_blocks\":%u,\"threads_per_block\":%u,\"verification\":\"%s\"",
        kib, writers, other ? "other" : "same", rmw ? "read_write" : "read", groups, lanes, bench_verification_label("full_cpu_v1"));
    bench_emit_iter(producer_name, 0, &producer, params);
    bench_emit_iter(consumer_name, 0, &consumer, params);
    bench_emit_summary(producer.gpu_ms + consumer.gpu_ms);
}
