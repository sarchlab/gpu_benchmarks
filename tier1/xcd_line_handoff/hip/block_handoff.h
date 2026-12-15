// Additional pattern of xcd_line_handoff. Shares the harness and validators.
extern "C" const unsigned char _binary_xcd_block_handoff_hsaco_start[];
extern "C" const unsigned char _binary_xcd_block_handoff_diag_hsaco_start[];

static void placements(uint32_t *device, unsigned blocks, unsigned rotation, bool other)
{
    std::vector<uint32_t> ids(2 * blocks);
    BENCH_TIMING_CHECK(hipMemcpy(ids.data(), device, ids.size() * 4, hipMemcpyDeviceToHost));
    unsigned cross = 0;
    for (unsigned chunk = 0; chunk < blocks; ++chunk) {
        const unsigned w = (chunk + blocks - rotation) % blocks;
        const unsigned src = ids[chunk], dst = ids[blocks + w];
        if (src >= 8 || dst >= 8) fail("Missing or invalid XCD placement");
        cross += src != dst;
        printf("chunk,%u,%u,%u,%u\n", chunk, src, w, dst);
    }
    // On B this is only a placement comparison. No A data is handed off.
    printf("{\"type\":\"placement\",\"shared\":%s,\"same_xcd\":%u,\"cross_xcd\":%u}\n",
           other ? "false" : "true", blocks - cross, cross);
}

static int block_handoff()
{
    const unsigned kib = number("BENCH_PARAM_payload_kib", {
        2048,4096,6144,8192,10240,12288,16384,20480,24576,28672,32768,
        40960,49152,65536,98304,131072,163840,196608,229376,262144,327680,393216});
    number("BENCH_PARAM_writers_per_line", {1});
    const bool other = option("BENCH_PARAM_consumer_buffer", "same", "other");
    const bool rmw = option("BENCH_PARAM_producer_op", "write", "read_write");
    const char *producer_op = rmw ? "read_write" : "write";
    const char *consumer_op = getenv("BENCH_PARAM_consumer_op");
    if (!consumer_op) consumer_op = "read";
    const bool read = !strcmp(consumer_op, "read");
    const bool overwrite = !strcmp(consumer_op, "write");
    if (!read && !overwrite && strcmp(consumer_op, "read_write"))
        fail("Unsupported BENCH_PARAM_consumer_op");
    unsigned rotation = number("BENCH_PARAM_rotation", {0,1,2,4,8});
    if (other && rotation) fail("Only rotation 0 is valid on the control buffer");
    const unsigned chunk = number("BENCH_PARAM_bytes_per_wave", {4096,8192});
    unsigned shift = chunk == 4096 ? 12 : 13;
    const bool diagnostic = option("XCD_HANDOFF_DIAGNOSTIC", "0", "1");
    const size_t bytes = size_t(kib) * 1024;
    unsigned blocks = bytes / chunk, zero = 0;
    const unsigned count = blocks * lanes;
    int device;
    hipDeviceProp_t props;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&props, device));
    if (std::string(props.gcnArchName).substr(0, 6) != "gfx942" ||
        (props.gcnArchName[6] && props.gcnArchName[6] != ':'))
        fail("block_handoff requires gfx942");

    const std::string suffix = diagnostic ? "_diag" : "";
    const std::string first = std::string("xcd_block_producer_") + producer_op + suffix;
    const std::string second = std::string("xcd_block_consumer_") + consumer_op + suffix;
    hipModule_t module;
    hipFunction_t produce, consume;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, diagnostic ?
        _binary_xcd_block_handoff_diag_hsaco_start : _binary_xcd_block_handoff_hsaco_start));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&produce, module, first.c_str()));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&consume, module, second.c_str()));
    uint32_t *a, *b, *sums, *src = nullptr, *dst = nullptr;
    BENCH_TIMING_CHECK(hipMalloc(&a, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&b, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&sums, count * 4));
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & (chunk - 1))
        fail("Payloads must be chunk aligned");
    std::vector<uint32_t> words(bytes / 4);
    for (uint32_t i = 0; i < words.size(); ++i) words[i] = i;
    BENCH_TIMING_CHECK(hipMemcpy(a, words.data(), bytes, hipMemcpyHostToDevice));
    for (uint32_t &word : words) ++word;
    BENCH_TIMING_CHECK(hipMemcpy(b, words.data(), bytes, hipMemcpyHostToDevice));
    BENCH_TIMING_CHECK(hipMemset(sums, 0xff, count * 4));
    if (diagnostic) {
        BENCH_TIMING_CHECK(hipMalloc(&src, blocks * 8));
        BENCH_TIMING_CHECK(hipMemset(src, 0xff, blocks * 8));
        dst = src + blocks;
    }
    uint32_t *input = other ? b : a;
    void *producer_args[] = {&a, &sums, &blocks, &zero, &shift, &zero, &src};
    void *consumer_args[] = {&input, &sums, &blocks, &rotation, &shift, &zero, &dst};

    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    const auto producer = bench_time_op(&timer, [&] {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(produce, blocks, 1, 1, lanes, 1, 1,
                                                0, nullptr, producer_args, nullptr));
    });
    const auto consumer = bench_time_op(&timer, [&] {
        BENCH_TIMING_CHECK(hipModuleLaunchKernel(consume, blocks, 1, 1, lanes, 1, 1,
                                                0, nullptr, consumer_args, nullptr));
    });
    bench_timer_destroy(&timer);
    if (bench_cpu_verify()) {
        std::vector<uint32_t> actual(count), expected(count, read ? 0u : UINT32_MAX);
        for (auto buffer : {a, b}) {
            BENCH_TIMING_CHECK(hipMemcpy(words.data(), buffer, bytes, hipMemcpyDeviceToHost));
            for (unsigned c = 0; c < blocks; ++c) {
                const unsigned w = (c + blocks - rotation) % blocks;
                const bool changed = !read && buffer == input;
                const unsigned add = changed ? w + (overwrite ? 3 : 4) : 1;
                for (unsigned j = 0; j < chunk / 4; ++j) {
                    const unsigned i = c * (chunk / 4) + j;
                    if (words[i] != i + add) fail("Unexpected block payload");
                    if (read && buffer == input) expected[w * lanes + (j / 4) % lanes] += i + 1;
                }
            }
        }
        BENCH_TIMING_CHECK(hipMemcpy(actual.data(), sums, count * 4, hipMemcpyDeviceToHost));
        if (actual != expected) fail("Unexpected block lane checksum");
    }
    if (diagnostic) {
        placements(src, blocks, rotation, other);
        BENCH_TIMING_CHECK(hipFree(src));
    }
    BENCH_TIMING_CHECK(hipFree(a));
    BENCH_TIMING_CHECK(hipFree(b));
    BENCH_TIMING_CHECK(hipFree(sums));
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    char params[384];
    snprintf(params, sizeof(params),
        "\"writers_per_line\":1,"
        "\"pattern\":\"block_handoff\",\"payload_kib\":%u,\"producer_op\":\"%s\","
        "\"consumer_op\":\"%s\",\"consumer_buffer\":\"%s\",\"rotation\":%u,"
        "\"bytes_per_wave\":%u,\"num_blocks\":%u,\"threads_per_block\":64,\"verification\":\"%s\"",
        kib, producer_op, consumer_op, other ? "other" : "same", rotation, chunk,
        blocks, bench_verification_label("full_cpu_v1"));
    bench_emit_iter(first.c_str(), 0, &producer, params);
    bench_emit_iter(second.c_str(), 0, &consumer, params);
    bench_emit_summary(producer.gpu_ms + consumer.gpu_ms);
    return 0;
}
