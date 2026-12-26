// ROCr tool loaded only in a calibration subprocess. All AQL kernel
// dispatches use the selected loaded code object, including runtime copies.
#include "object.hpp"
#include <atomic>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#if defined(__x86_64__)
#include <emmintrin.h>
#endif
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
    Load *load_agent;
    decltype(hsa_executable_destroy) *unload;
    decltype(hsa_shut_down) *shutdown;
#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
    decltype(hsa_amd_queue_create) *batch;
#endif
    std::mutex lock;
    std::map<hsa_queue_t *, std::unique_ptr<Queue>> queues;
    Images images;
    Constants constants;
    std::atomic<uint64_t> generation{0};
    std::atomic<uint64_t> claimed{0};
    std::atomic<uint64_t> sequence{0};
    std::mutex output;
    bool stopping = false;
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

// A large-BAR HIP process can use GPU-local kernargs. Moving those to
// system memory would change the cost of the original kernel's scalar loads.
struct Placement {
    hsa_amd_memory_pool_t pool{};
    uint32_t flags = 0;
    uint32_t allocation = 0;
    bool device = false;
    unsigned char *host = nullptr;

    string label() const {
        string name = device ? "gpu" : "cpu";
        if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) name += "-coarse";
        else name += "-fine";
        if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) name += "-kernarg";
        if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED) name += "-extended";
        return name;
    }
};

hsa_status_t matching_pool(hsa_amd_memory_pool_t pool, void *arg) {
    auto &where = *static_cast<Placement *>(arg);
    hsa_amd_segment_t segment{};
    uint32_t flags = 0;
    if (!hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) &&
        segment == HSA_AMD_SEGMENT_GLOBAL &&
        !hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) &&
        flags == where.flags)
        where.pool = pool;
    return HSA_STATUS_SUCCESS;
}

Placement placement(const void *address, size_t length, hsa_agent_t gpu) {
    hsa_amd_pointer_info_t info{};
    info.size = sizeof(info);
    HSA(hsa_amd_pointer_info, address, &info, nullptr, nullptr, nullptr);
    require(info.size >= sizeof(info) &&
            (info.type == HSA_EXT_POINTER_TYPE_HSA || info.type == HSA_EXT_POINTER_TYPE_LOCKED) &&
            info.agentBaseAddress && info.hostBaseAddress && info.agentOwner.handle,
            "unknown or unmapped kernarg allocation");
    hsa_device_type_t type{};
    HSA(hsa_agent_get_info, info.agentOwner, HSA_AGENT_INFO_DEVICE, &type);
    Placement where;
    where.device = type == HSA_DEVICE_TYPE_GPU;
    require(type == HSA_DEVICE_TYPE_CPU || (where.device && info.agentOwner.handle == gpu.handle &&
            (info.alloc_flags & HSA_AMD_POINTER_INFO_ALLOC_FLAG_HOST_ACCESS)),
            "kernargs outside host-accessible local memory");
    auto offset = reinterpret_cast<uintptr_t>(address) - reinterpret_cast<uintptr_t>(info.agentBaseAddress);
    require(offset <= info.sizeInBytes && length <= info.sizeInBytes - offset,
            "truncated kernarg allocation");
    where.host = static_cast<unsigned char *>(info.hostBaseAddress) + offset;
    where.flags = info.global_flags;
    if (info.alloc_flags & HSA_AMD_POINTER_INFO_ALLOC_FLAG_EXECUTABLE)
        where.allocation = HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG;
    HSA(hsa_amd_agent_iterate_memory_pools, info.agentOwner, matching_pool, &where);
    require(where.pool.handle, "no pool matching original kernargs");
    return where;
}

void publish_device_args(unsigned char *ptr, size_t bytes) {
    // Match ROCclr's DeviceKernelArgsReadback ordering on PCIe. The
    // last byte is in our zero-filled trailer padding.
    volatile unsigned char *sentinel = ptr + bytes - 1;
#if defined(__x86_64__)
    _mm_sfence();
    *sentinel = 0;
    _mm_mfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *sentinel = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    require(*sentinel == 0, "kernarg readback failed");
}

using SlotKey = std::tuple<uint64_t, uint32_t, size_t>;

struct Slot {
    void *memory = nullptr;
    size_t capacity = 0;
    SlotKey key{};

    void release() {
        if (memory) {
            HSA(hsa_amd_memory_pool_free, memory);
            state->claimed -= capacity;
            memory = nullptr;
            capacity = 0;
        }
    }
};

// Logs are never kernargs. Require GPU ownership and coarse-grained
// global memory. The host need not have a direct mapping of the allocation.
hsa_status_t log_pool(hsa_amd_memory_pool_t pool, void *arg) {
    auto &where = *static_cast<Placement *>(arg);
    if (where.pool.handle) return HSA_STATUS_SUCCESS;
    bool allowed = false;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                     &allowed) == HSA_STATUS_SUCCESS && allowed)
        return matching_pool(pool, arg);
    return HSA_STATUS_SUCCESS;
}

struct Record {
    uint64_t id;
    Packet packet;
    string sha;
    string location;
    size_t waves;
};

struct Pending {
    hsa_signal_t done{};
    uint64_t last = 0;
    std::vector<Slot> arguments;
};

struct Block {
    Slot storage;
    LogBlock<Record> log;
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
    Placement vram;
    Slot staging;
    std::deque<Block> blocks;
    uint64_t completed = 0;
    std::multimap<SlotKey, Slot> retired;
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
        vram.flags = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED;
        vram.device = true;
        HSA(hsa_amd_agent_iterate_memory_pools, agent, log_pool, &vram);
        require(vram.pool.handle, "no GPU-local coarse-grained wave log pool");
    }

    Slot allocate(size_t bytes, const Placement &where) {
        bytes = (bytes+4095) & ~size_t(4095);
        SlotKey key{where.pool.handle, where.allocation, bytes};
        // Do not strand a large wave block behind a tiny argument allocation.
        auto it = retired.find(key);
        if (it != retired.end()) {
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
        Slot slot{nullptr, bytes, key};
        HSA(hsa_amd_memory_pool_allocate, where.pool, bytes, where.allocation, &slot.memory);
        if (!where.device)
            HSA(hsa_amd_agents_allow_access, 1, &agent, nullptr, slot.memory);
        return slot;
    }

    void new_block(size_t waves) {
        size_t capacity = block_waves(waves);
        size_t bytes = capacity * sizeof(Pair);
        size_t window = std::min(capacity, copy_waves) * sizeof(Pair);
        if (staging.capacity < window) {
            staging.release();
            staging = allocate(window, Placement{pool});
        }
        auto storage = allocate(bytes, vram);
        hsa_amd_pointer_info_t info{};
        info.size = sizeof(info);
        HSA(hsa_amd_pointer_info, storage.memory, &info, nullptr, nullptr, nullptr);
        require(info.size >= sizeof(info) && info.agentOwner.handle == agent.handle &&
                info.global_flags == vram.flags && info.agentBaseAddress == storage.memory &&
                info.sizeInBytes >= bytes, "wrong wave log allocation");
        // Clear even recycled records. ROCr selects the transfer mechanism
        // for hsa_memory_copy, which may contend with active dispatches.
        std::memset(staging.memory, 0, window);
        auto *base = static_cast<unsigned char *>(storage.memory);
        for (size_t i = 0; i < bytes; i += window)
            HSA(hsa_memory_copy, base + i, staging.memory, std::min(window, bytes - i));
        blocks.push_back({storage, {capacity, 0, {}}});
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
            kernel->load({&loader, packet.kernel_object, state->images}, arch, agent, state->load_agent);
        }
        state->constants.apply(kernel->original_executable, kernel->src_base,
            kernel->dst_base, kernel->constants, kernel->seen,
            [&](uint64_t to, uint64_t from, size_t bytes) {
                auto dest = reinterpret_cast<void *>(to);
                hsa_executable_t owner{};
                HSA(loader.hsa_ven_amd_loader_query_executable, dest, &owner);
                require(owner.handle == kernel->exe.handle, "wrong constant destination");
                HSA(hsa_memory_copy, dest, reinterpret_cast<void *>(from), bytes);
            });
        Trailer args{};
        size_t waves = layout(packet, &args);
        const Placement host{pool};
        if (blocks.empty() || !blocks.back().log.fits(waves)) {
            flush_logs(true);
            new_block(waves);
        }
        require(packet.kernarg_address || !kernel->copied, "missing original arguments");
        auto source = packet.kernarg_address ?
            placement(packet.kernarg_address, kernel->copied, agent) : host;
        auto arguments = allocate(kernel->size, source);
        auto dest = placement(arguments.memory, kernel->size, agent);
        require(!packet.kernarg_address || source.label() == dest.label(),
                "kernarg memory placement changed");
        batch.last = ++state->sequence;
        batch.arguments.push_back(arguments);
        auto &block = blocks.back();
        auto offset = block.log.append({batch.last, packet, kernel->digest, dest.label(), waves});
        args.output = reinterpret_cast<uintptr_t>(block.storage.memory) + offset * sizeof(Pair);
        auto *ptr = dest.host;
        require(reinterpret_cast<uintptr_t>(arguments.memory) % kernel->alignment == 0,
                "bad kernarg alignment");
        std::memset(ptr, 0, kernel->size);
        if (kernel->copied) std::memcpy(ptr, source.host, kernel->copied);
        std::memcpy(ptr+kernel->offset, &args, sizeof(args));
        if (dest.device) publish_device_args(ptr, kernel->size);
        packet.kernarg_address = arguments.memory;
        packet.kernel_object = kernel->object;
    }

    void flush_logs(bool seal) {
        while (!blocks.empty() && (seal || blocks.size() > 1)) {
            auto &block = blocks.front();
            if (!block.log.ready(completed)) break;
            auto *src = static_cast<const Pair *>(block.storage.memory);
            block.log.read(static_cast<Pair *>(staging.memory), staging.capacity / sizeof(Pair),
                [&](size_t offset, size_t count) {
                    HSA(hsa_memory_copy, staging.memory, src + offset, count * sizeof(Pair));
                }, [&](const Record &record, Pair span) { emit(record, span); });
            retired.emplace(block.storage.key, block.storage);
            blocks.pop_front();
        }
    }

    void emit(const Record &record, Pair span) {
        const auto &p = record.packet;
        std::lock_guard<std::mutex> lock(state->output);
        require(!state->completed, "late dispatch after process exit");
        state->stream << record.id << ' ' << agent.handle << ' ' << id
                      << ' ' << p.grid_size_x << ' ' << p.grid_size_y << ' ' << p.grid_size_z
                      << ' ' << p.workgroup_size_x << ' ' << p.workgroup_size_y << ' ' << p.workgroup_size_z
                      << ' ' << span.begin << ' ' << span.end << ' ' << record.sha
                      << ' ' << p.private_segment_size << ' ' << p.group_segment_size
                      << ' ' << record.location << '\n';
        require(state->stream.good(), "cannot write wave summary");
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
            completed = batch.last;
            for (auto &slot : batch.arguments)
                retired.emplace(slot.key, slot);
            HSA(hsa_signal_destroy, batch.done);
            batches.pop_front();
        }
        flush_logs(wait);
        if (batches.empty()) {
            for (auto &k : previous) k->release(state->unload);
            previous.clear();
        }
    }

    void close() {
        std::lock_guard<std::mutex> guard(mutex);
        drain(true);
        require(blocks.empty(), "incomplete wave log");
        staging.release();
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
        auto type = out[i].header & 0xff;
        require(type != HSA_PACKET_TYPE_VENDOR_SPECIFIC ||
                (out[i].setup & 0xff) != HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH,
                "extended cluster dispatch unsupported");
        if (type == HSA_PACKET_TYPE_KERNEL_DISPATCH) {
            if (pending.arguments.empty()) {
                std::lock_guard<std::mutex> lock(state->output);
                require(!state->stopping, "late dispatch after process exit");
            }
            q.prepare(out[i], pending);
        }
    }
    if (!pending.arguments.empty()) {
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
    // Only stream-selection experiments request creation order. Record it
    // before the handle becomes visible to the application. Queue IDs are
    // opaque and need not be contiguous or start at one.
    if (const char *path = std::getenv("GPUBENCH_CLOCK_QUEUE_ORDER")) {
        std::ofstream log(path, std::ios::app);
        log << agent.handle << ',' << (*queue)->id << std::endl;
        require(log.good(), "cannot record queue creation order");
    }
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

hsa_status_t load_agent(hsa_executable_t exe, hsa_agent_t agent,
                        hsa_code_object_reader_t reader, const char *options,
                        hsa_loaded_code_object_t *loaded) try {
    hsa_loaded_code_object_t co{};
    auto status = state->load_agent(exe, agent, reader, options, &co);
    if (status) return status;
    pin(state->images, exe, co);
    if (loaded) *loaded = co;
    return HSA_STATUS_SUCCESS;
} catch (const std::exception &e) { fatal(e.what()); }

hsa_status_t destroy_executable(hsa_executable_t exe) {
    return state->images.unload(exe.handle, [&] {
        auto status = state->unload(exe);
        if (!status) {
            state->constants.forget(exe.handle);
            ++state->generation;
        }
        return status;
    });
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
    if (!state) return;
    std::lock_guard<std::mutex> guard(state->lock);
    {
        std::lock_guard<std::mutex> lock(state->output);
        if (state->completed) return;
        state->stopping = true;
    }
    for (auto &q : state->queues) q.second->close();
    std::lock_guard<std::mutex> lock(state->output);
    state->stream << "complete " << state->sequence << std::endl;
    require(state->stream.good(), "cannot finish wave summary");
    state->completed = true;
} catch (const std::exception &e) { fatal(e.what()); }

}  // namespace wave_clock

// Called only after successful synchronous hipMemcpyToSymbol in a runner.
extern "C" void GpuBenchConstantWritten(void *address, size_t bytes) try {
    using namespace wave_clock;
    require(state, "missing HSA tool for constant update");
    Loader loader{};
    HSA(hsa_system_get_major_extension_table, HSA_EXTENSION_AMD_LOADER, 1,
        sizeof(loader), &loader);
    hsa_executable_t exe{};
    HSA(loader.hsa_ven_amd_loader_query_executable, address, &exe);
    state->constants.written(exe.handle, reinterpret_cast<uintptr_t>(address), bytes);
} catch (const std::exception &e) { wave_clock::fatal(e.what()); }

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
    state->load_agent = api->core_->hsa_executable_load_agent_code_object_fn;
    state->unload = api->core_->hsa_executable_destroy_fn;
    state->shutdown = api->core_->hsa_shut_down_fn;
    api->core_->hsa_executable_load_agent_code_object_fn = load_agent;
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
