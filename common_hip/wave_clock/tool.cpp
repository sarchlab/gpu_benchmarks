// ROCr tool loaded only in a calibration subprocess. All AQL kernel
// dispatches use the selected loaded code object, including runtime copies.
#include "object.hpp"
#include <atomic>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace wave_clock {

[[noreturn]] void fatal(const char *reason) {
    std::fprintf(stderr, "wave-clock: %s\n", reason);
    std::fflush(stderr);
    std::_Exit(72);
}

struct Queue;
struct State {
    decltype(hsa_queue_destroy) *destroy;
    decltype(hsa_amd_queue_intercept_create) *create;
    decltype(hsa_amd_queue_intercept_register) *install;
    decltype(hsa_executable_destroy) *unload;
    decltype(hsa_shut_down) *shutdown;
#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
    decltype(hsa_amd_queue_create) *batch;
#endif
    std::mutex lock;
    std::map<hsa_queue_t *, std::unique_ptr<Queue>> queues;
    std::atomic<uint64_t> generation{0};
    std::atomic<uint64_t> claimed{0};
    std::atomic<uint64_t> sequence{0};
    std::mutex output;
    bool completed = false;
    std::ofstream stream;
};

State *state;

hsa_status_t find_pool(hsa_amd_memory_pool_t p, void *data) {
    auto &result = *static_cast<hsa_amd_memory_pool_t *>(data);
    hsa_amd_segment_t segment{};
    uint32_t flags = 0;
    constexpr auto want = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED |
                          HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT;
    if (!hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) &&
        segment == HSA_AMD_SEGMENT_GLOBAL &&
        !hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) &&
        (flags & want) == want)
        result = p;
    return HSA_STATUS_SUCCESS;
}

hsa_status_t cpu_pool(hsa_agent_t agent, void *data) {
    hsa_device_type_t type{};
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type)) return HSA_STATUS_ERROR;
    if (type == HSA_DEVICE_TYPE_CPU && !static_cast<hsa_amd_memory_pool_t *>(data)->handle)
        return hsa_amd_agent_iterate_memory_pools(agent, find_pool, data);
    return HSA_STATUS_SUCCESS;
}

struct Slot {
    void *memory = nullptr;
    size_t capacity = 0;

    void release() {
        if (memory) {
            HSA(hsa_amd_memory_pool_free, memory);
            state->claimed -= capacity;
            memory = nullptr;
        }
    }
};

struct Record {
    uint64_t id;
    Packet packet;
    string sha;
    Slot storage;
    Pair *log;
    size_t waves;
};

struct Pending {
    hsa_signal_t done{};
    std::vector<Record> launches;
};

struct Queue {
    hsa_agent_t agent;
    uint64_t id;
    Loader loader{};
    hsa_amd_memory_pool_t pool{};
    string arch;
    std::map<uint64_t, std::unique_ptr<Kernel>> cache;
    std::vector<std::unique_ptr<Kernel>> previous;
    std::mutex mutex;
    std::deque<Pending> batches;
    std::multimap<size_t, Slot> retired;
    uint64_t generation = 0;

    Queue(hsa_agent_t gpu, uint64_t queue) : agent(gpu), id(queue) {}

    void init() {
        char name[64]{};
        HSA(hsa_agent_get_info, agent, HSA_AGENT_INFO_NAME, name);
        arch = name;
        require(arch == "gfx942" || arch == "gfx950", "unsupported GPU");
        uint64_t hz = 0;
        HSA(hsa_agent_get_info, agent,
            static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_TIMESTAMP_FREQUENCY), &hz);
        require(hz == frequency, "unsupported hardware timestamp frequency");
        HSA(hsa_system_get_major_extension_table, HSA_EXTENSION_AMD_LOADER, 1,
            sizeof(loader), &loader);
        HSA(hsa_iterate_agents, cpu_pool, &pool);
        require(pool.handle != 0, "no fine-grained kernarg pool");
    }

    Slot allocate(size_t bytes) {
        bytes = (bytes+4095) & ~size_t(4095);
        if (auto it = retired.lower_bound(bytes); it != retired.end()) {
            Slot slot = it->second;
            retired.erase(it);
            return slot;
        }
        while (!retired.empty() && state->claimed + bytes > budget) {
            auto it = retired.begin();
            it->second.release();
            retired.erase(it);
        }
        require(state->claimed.fetch_add(bytes) + bytes <= budget,
                "outstanding wave storage exceeds 2 GiB");
        Slot slot{nullptr, bytes};
        HSA(hsa_amd_memory_pool_allocate, pool, bytes, 0, &slot.memory);
        HSA(hsa_amd_agents_allow_access, 1, &agent, nullptr, slot.memory);
        return slot;
    }

    void prepare(Packet &packet, Pending &batch) {
        if (!pool.handle) init();
        // A subsequent module can reuse a descriptor address. Keep old
        // executable readers live until their last observed batch drains.
        auto epoch = state->generation.load();
        if (epoch != generation) {
            for (auto &k : cache) previous.push_back(std::move(k.second));
            cache.clear();
            generation = epoch;
        }
        auto &kernel = cache[packet.kernel_object];
        if (!kernel) {
            kernel = std::make_unique<Kernel>();
            kernel->load({&loader, packet.kernel_object, {}}, arch, agent);
        }
        Trailer args{};
        size_t waves = layout(packet, &args);
        size_t log_offset = (kernel->size + 63u) & ~63u;
        auto slot = allocate(log_offset + waves * sizeof(Pair));
        auto *ptr = static_cast<unsigned char *>(slot.memory);
        require(reinterpret_cast<uintptr_t>(ptr) % kernel->alignment == 0, "bad kernarg alignment");
        std::memset(ptr, 0, log_offset + waves*sizeof(Pair));
        if (kernel->copied) {
            require(packet.kernarg_address, "missing original arguments");
            std::memcpy(ptr, packet.kernarg_address, kernel->copied);
        }
        auto *log = reinterpret_cast<Pair *>(ptr+log_offset);
        args.output = reinterpret_cast<uintptr_t>(log);
        std::memcpy(ptr+kernel->offset, &args, sizeof(args));
        packet.kernarg_address = ptr;
        packet.kernel_object = kernel->object;
        batch.launches.push_back({++state->sequence, packet, kernel->digest, slot, log, waves});
    }

    // Only check completed signals inside the intercept callback. The
    // writer may defer packets when the wrapped queue is full.
    void drain(bool wait) {
        while (!batches.empty()) {
            auto &batch = batches.front();
            if (hsa_signal_load_scacquire(batch.done) != 0) {
                if (!wait) break;
                auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                while (hsa_signal_load_scacquire(batch.done) != 0) {
                    require(std::chrono::steady_clock::now() < deadline, "queue drain timed out");
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
            for (auto &record : batch.launches) {
                Pair span = measure(record.log, record.waves);
                const auto &p = record.packet;
                {
                    std::lock_guard<std::mutex> lock(state->output);
                    require(!state->completed, "late dispatch after process exit");
                    state->stream << record.id << ' ' << agent.handle << ' ' << id
                                  << ' ' << p.grid_size_x << ' ' << p.grid_size_y << ' ' << p.grid_size_z
                                  << ' ' << p.workgroup_size_x << ' ' << p.workgroup_size_y << ' ' << p.workgroup_size_z
                                  << ' ' << span.begin << ' ' << span.end << ' ' << record.sha
                                  << ' ' << p.private_segment_size << ' ' << p.group_segment_size << '\n';
                    require(state->stream.good(), "cannot write wave summary");
                }
                retired.emplace(record.storage.capacity, record.storage);
            }
            HSA(hsa_signal_destroy, batch.done);
            batches.pop_front();
        }
        if (batches.empty()) {
            for (auto &k : previous) k->release(state->unload);
            previous.clear();
        }
    }

    void close() {
        std::lock_guard<std::mutex> guard(mutex);
        drain(true);
        for (auto &slot : retired) slot.second.release();
        retired.clear();
        for (auto &kernel : cache) kernel.second->release(state->unload);
        cache.clear();
    }
};

void intercept(const void *packets, uint64_t count, uint64_t, void *opaque,
               hsa_amd_queue_intercept_packet_writer write) try {
    auto &q = *static_cast<Queue *>(opaque);
    std::lock_guard<std::mutex> guard(q.mutex);
    q.drain(false);
    std::vector<Packet> out(count+1);
    std::memcpy(out.data(), packets, count*sizeof(Packet));
    Pending pending;
    for (size_t i = 0; i < count; ++i) {
        if ((out[i].header & 0xff) == HSA_PACKET_TYPE_KERNEL_DISPATCH)
            q.prepare(out[i], pending);
    }
    if (!pending.launches.empty()) {
        // One system-release barrier for the whole batch. Never replace
        // application signals, including null signals and shared signals.
        hsa_barrier_and_packet_t fence{};
        fence.header = HSA_PACKET_TYPE_BARRIER_AND | (1 << HSA_PACKET_HEADER_BARRIER) |
                       (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
        HSA(hsa_signal_create, 1, 0, nullptr, &pending.done);
        fence.completion_signal = pending.done;
        static_assert(sizeof(fence) == sizeof(Packet));
        std::memcpy(&out[count++], &fence, sizeof(fence));
        q.batches.emplace_back(std::move(pending));
    }
    std::atomic_thread_fence(std::memory_order_release);
    write(out.data(), count);
} catch (const std::exception &e) { fatal(e.what()); }

hsa_status_t create_queue(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
                          void (*callback)(hsa_status_t, hsa_queue_t *, void *), void *arg,
                          uint32_t priv, uint32_t group, hsa_queue_t **queue) try {
    auto status = state->create(agent, size, type, callback, arg, priv, group, queue);
    if (status) return status;
    auto ptr = std::make_unique<Queue>(agent, (*queue)->id);
    HSA(state->install, *queue, intercept, ptr.get());
    std::lock_guard<std::mutex> lock(state->lock);
    state->queues.emplace(*queue, std::move(ptr));
    return HSA_STATUS_SUCCESS;
} catch (const std::exception &e) { fatal(e.what()); }

#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
hsa_status_t create_batch(hsa_agent_t agent, hsa_amd_queue_create_desc_t *descs, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        auto &d = descs[i];
        if (d.engine_type != HSA_AMD_QUEUE_ENGINE_COMPUTE) {
            auto status = state->batch(agent, &d, 1);
            if (status) return status;
            continue;
        }
        if (d.flags || d.version != HSA_AMD_QUEUE_CREATE_DESC_VERSION ||
            d.queue_size_bytes % sizeof(Packet)) fatal("unsupported compute queue placement");
        auto &p = d.engine.compute;
        auto status = create_queue(agent, d.queue_size_bytes/sizeof(Packet), p.type,
                                   d.callback, d.callback_data, p.private_segment_size,
                                   UINT32_MAX, &d.queue);
        if (!status && p.cu_mask_count)
            status = hsa_amd_queue_cu_set_mask(d.queue, p.cu_mask_count, p.cu_mask);
        if (!status && d.priority != HSA_AMD_QUEUE_PRIORITY_NORMAL)
            status = hsa_amd_queue_set_priority(d.queue, d.priority);
        if (status) return status;
    }
    return HSA_STATUS_SUCCESS;
}
#endif

hsa_status_t destroy_queue(hsa_queue_t *queue) try {
    std::unique_ptr<Queue> ptr;
    {
        std::lock_guard<std::mutex> lock(state->lock);
        if (auto node = state->queues.extract(queue)) ptr = std::move(node.mapped());
    }
    if (ptr) ptr->close();
    return state->destroy(queue);
} catch (const std::exception &e) { fatal(e.what()); }

hsa_status_t destroy_executable(hsa_executable_t exe) {
    auto status = state->unload(exe);
    if (!status) ++state->generation;
    return status;
}

// ROCr decrements its open count before invoking OnUnload. Drain while
// the API is still live, including for callers that explicitly shut down.
hsa_status_t shutdown() try {
    {
        std::lock_guard<std::mutex> guard(state->lock);
        for (auto &q : state->queues) q.second->close();
    }
    return state->shutdown();
} catch (const std::exception &e) { fatal(e.what()); }

// Some HIP programs leave queue teardown to process exit.
void finish() try {
    if (!state || state->completed) return;
    std::lock_guard<std::mutex> guard(state->lock);
    for (auto &q : state->queues) q.second->close();
    state->stream << "complete " << state->sequence << std::endl;
    require(state->stream.good(), "cannot finish wave summary");
    state->completed = true;
} catch (const std::exception &e) { fatal(e.what()); }

}  // namespace wave_clock

extern "C" bool OnLoad(HsaApiTable *api, uint64_t, uint64_t, const char *const *) try {
    using namespace wave_clock;
    require(!state, "multiple HSA tool instances");
    state = new State;
    string trace = env("GPUBENCH_CLOCK_TMP") + "/" + std::to_string(getpid()) + ".trace";
    state->stream.open(trace, std::ios::out | std::ios::app);
    require(state->stream.good(), "cannot open wave summary");
    state->create = api->amd_ext_->hsa_amd_queue_intercept_create_fn;
    state->install = api->amd_ext_->hsa_amd_queue_intercept_register_fn;
    state->destroy = api->core_->hsa_queue_destroy_fn;
    state->unload = api->core_->hsa_executable_destroy_fn;
    state->shutdown = api->core_->hsa_shut_down_fn;
    api->core_->hsa_executable_destroy_fn = destroy_executable;
    api->core_->hsa_shut_down_fn = wave_clock::shutdown;
    api->core_->hsa_queue_create_fn = create_queue;
    api->core_->hsa_queue_destroy_fn = destroy_queue;
#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
    state->batch = api->amd_ext_->hsa_amd_queue_create_fn;
    api->amd_ext_->hsa_amd_queue_create_fn = create_batch;
#endif
    std::atexit(finish);
    return true;
} catch (const std::exception &e) { wave_clock::fatal(e.what()); }

// HIP may still destroy its queues after our exit callback. Retain the
// wrapped functions until ROCr finally unloads the tool.
extern "C" void OnUnload() {
    wave_clock::finish();
    delete wave_clock::state;
    wave_clock::state = nullptr;
}
