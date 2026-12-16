#ifndef EMPTY_KERNEL_AQL_H
#define EMPTY_KERNEL_AQL_H

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <hsa/hsa.h>
#include <string>
#include <unistd.h>

#include "../../../common_hip/bench_timing.h"

static inline void aql_check(hsa_status_t result, const char *operation)
{
    if (result == HSA_STATUS_SUCCESS)
        return;
    const char *description = "unknown";
    hsa_status_string(result, &description);
    fprintf(stderr, "%s: %s\n", operation, description);
    exit(EXIT_FAILURE);
}

#define AQL_CHECK(call) aql_check((call), #call)

struct AqlAgentSelection {
    hsa_agent_t gpu = {};
    unsigned count = 0;
};

static hsa_status_t select_aql_agent(hsa_agent_t agent, void *data)
{
    auto *selection = static_cast<AqlAgentSelection *>(data);
    hsa_device_type_t type;
    hsa_status_t status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (status == HSA_STATUS_SUCCESS && type == HSA_DEVICE_TYPE_GPU) {
        selection->gpu = agent;
        selection->count++;
    }
    return status;
}

static uint16_t packet_header(uint16_t release)
{
    return (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
           (1u << HSA_PACKET_HEADER_BARRIER) |
           (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
           (release << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
}

static void wait_for_packet(hsa_signal_t signal)
{
    if (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX,
                                  HSA_WAIT_STATE_BLOCKED) != 0) {
        fprintf(stderr, "AQL completion signal did not reach zero\n");
        exit(EXIT_FAILURE);
    }
}

static int run_empty_kernel_aql(const char *program, int num_blocks, int block_size,
                                int launch_count, bool sync_each, const char *release_name)
{
    uint16_t release;
    if (strcmp(release_name, "none") == 0)
        release = HSA_FENCE_SCOPE_NONE;
    else if (strcmp(release_name, "agent") == 0)
        release = HSA_FENCE_SCOPE_AGENT;
    else if (strcmp(release_name, "system") == 0)
        release = HSA_FENCE_SCOPE_SYSTEM;
    else {
        fprintf(stderr, "release_fence must be none, agent, or system for direct AQL\n");
        return EXIT_FAILURE;
    }
    if (num_blocks != 1 || block_size != 128 || launch_count != 3) {
        fprintf(stderr, "direct AQL requires 1 workgroup of 128 threads and three launches\n");
        return EXIT_FAILURE;
    }

    AQL_CHECK(hsa_init());
    AqlAgentSelection selected;
    AQL_CHECK(hsa_iterate_agents(select_aql_agent, &selected));
    if (selected.count != 1) {
        fprintf(stderr, "direct AQL requires exactly one visible HSA GPU\n");
        return EXIT_FAILURE;
    }
    const hsa_agent_t gpu = selected.gpu;
    std::string object_path(program);
    const auto slash = object_path.find_last_of('/');
    object_path = (slash == std::string::npos ? "" : object_path.substr(0, slash+1)) +
                  "empty_kernel_aql.hsaco";
    int descriptor = open(object_path.c_str(), O_RDONLY);
    if (descriptor < 0) {
        perror(object_path.c_str());
        return EXIT_FAILURE;
    }
    hsa_code_object_reader_t reader;
    AQL_CHECK(hsa_code_object_reader_create_from_file(descriptor, &reader));
    hsa_profile_t profile;
    AQL_CHECK(hsa_agent_get_info(gpu, HSA_AGENT_INFO_PROFILE, &profile));
    hsa_executable_t executable;
    AQL_CHECK(hsa_executable_create_alt(profile, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                       nullptr, &executable));
    AQL_CHECK(hsa_executable_load_agent_code_object(executable, gpu, reader, nullptr, nullptr));
    AQL_CHECK(hsa_executable_freeze(executable, nullptr));
    hsa_executable_symbol_t symbol;
    AQL_CHECK(hsa_executable_get_symbol_by_name(executable, "empty_kernel.kd", &gpu, &symbol));
    uint64_t kernel_object;
    uint32_t kernarg_size, private_size, group_size;
    AQL_CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                                            &kernel_object));
    AQL_CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
                                            &kernarg_size));
    AQL_CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
                                            &private_size));
    AQL_CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
                                            &group_size));
    if (kernarg_size || private_size || group_size) {
        fprintf(stderr, "expected an empty kernel with no kernarg, private or group segment\n");
        return EXIT_FAILURE;
    }

    uint32_t queue_size;
    AQL_CHECK(hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &queue_size));
    hsa_queue_t *queue;
    AQL_CHECK(hsa_queue_create(gpu, queue_size, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr,
                               UINT32_MAX, UINT32_MAX, &queue));
    struct PacketRecord {
        hsa_signal_t completion;
        uint64_t queue_index;
        uint32_t published_word;
    };
    std::array<PacketRecord, 3> packets{};
    for (auto &record : packets)
        AQL_CHECK(hsa_signal_create(1, 0, nullptr, &record.completion));

    bench_pass_warm();
    const uint16_t header = packet_header(release);
    const uint16_t setup = 1u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    const uint32_t expected = header | (uint32_t(setup) << 16);
    for (auto &record : packets) {
        record.queue_index = hsa_queue_add_write_index_relaxed(queue, 1);
        auto *ring = static_cast<hsa_kernel_dispatch_packet_t *>(queue->base_address);
        auto &packet = ring[record.queue_index & (queue->size - 1)];
        packet.workgroup_size_x = block_size;
        packet.workgroup_size_y = packet.workgroup_size_z = 1;
        packet.reserved0 = 0;
        packet.grid_size_x = block_size;
        packet.grid_size_y = packet.grid_size_z = 1;
        packet.private_segment_size = packet.group_segment_size = 0;
        packet.kernel_object = kernel_object;
        packet.kernarg_address = nullptr;
        packet.reserved2 = 0;
        packet.completion_signal = record.completion;

        // Publish header and dimensional setup as the first 32-bit queue word.
        // Read back the host-published header from the application queue view.
        auto *header_word = reinterpret_cast<uint32_t *>(&packet);
        __atomic_store_n(header_word, expected, __ATOMIC_RELEASE);
        record.published_word = __atomic_load_n(header_word, __ATOMIC_ACQUIRE);
        if (record.published_word != expected) {
            fprintf(stderr, "AQL packet header readback mismatch\n");
            exit(EXIT_FAILURE);
        }
        hsa_signal_store_screlease(queue->doorbell_signal, record.queue_index);
        if (sync_each)
            wait_for_packet(record.completion);
    }
    if (!sync_each)
        wait_for_packet(packets.back().completion);

    for (size_t i = 0; i < packets.size(); i++) {
        const uint32_t word = packets[i].published_word;
        printf("{\"type\":\"aql_packet\",\"launch\":%zu,\"queue_index\":%llu,"
               "\"header\":%u,\"setup\":%u,\"release_fence\":\"%s\"}\n",
               i + 1, static_cast<unsigned long long>(packets[i].queue_index),
               word & 0xffff, word >> 16, release_name);
    }
    for (const auto &record : packets)
        AQL_CHECK(hsa_signal_destroy(record.completion));
    AQL_CHECK(hsa_queue_destroy(queue));
    AQL_CHECK(hsa_executable_destroy(executable));
    AQL_CHECK(hsa_code_object_reader_destroy(reader));
    close(descriptor);
    AQL_CHECK(hsa_shut_down());
    return EXIT_SUCCESS;
}

#undef AQL_CHECK

#endif
