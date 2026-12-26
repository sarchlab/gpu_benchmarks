#pragma once
#include "measure.hpp"

#include <atomic>
#include <cerrno>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace wave_clock {

// JIT callers can release or overwrite the backing bytes before the first
// dispatch. Keep the exact ELF for each live application load, including
// executables with several objects or several kernels in one object.
struct Images {
    using Image = std::shared_ptr<const std::string>;
    static constexpr uint64_t limit = 4ull << 30;
    std::mutex mutex;
    std::map<uint64_t, std::map<uint64_t, Image>> live;
    std::shared_ptr<std::atomic<uint64_t>> used = std::make_shared<std::atomic<uint64_t>>(0);

    uint64_t resident() const { return used->load(); }

    template<typename Read>
    void save(uint64_t exe, uint64_t object, uint64_t size, Read read) {
        std::lock_guard<std::mutex> lock(mutex);
        require(exe && object && size >= 4 && size <= limit - resident(),
                "invalid load or source images exceed 4 GiB");
        auto bytes = read();
        require(bytes->compare(0, 4, "\177ELF") == 0, "loaded object is not an ELF image");
        // An in-flight lookup may briefly outlive its executable. Charge
        // the image until the last reference is released, even on failure.
        *used += size;
        Image image(bytes.release(), [counter = used, size](const std::string *p) {
            delete p;
            *counter -= size;
        });
        require(live[exe].emplace(object, std::move(image)).second, "duplicate loaded object");
    }

    void memory(uint64_t exe, uint64_t object, const void *base, uint64_t size) {
        require(base, "missing code object memory");
        save(exe, object, size, [&] {
            return std::make_unique<std::string>(static_cast<const char *>(base), size);
        });
    }

    void file(uint64_t exe, uint64_t object, int fd) {
        struct stat st{};
        require(!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0,
                "invalid code object file");
        save(exe, object, st.st_size, [&] {
            auto out = std::make_unique<std::string>(st.st_size, '\0');
            for (off_t pos = 0; pos < st.st_size;) {
                auto n = pread(fd, out->data() + pos, st.st_size - pos, pos);
                if (n < 0 && errno == EINTR) continue;
                require(n > 0, "cannot read code object");
                pos += n;
            }
            return out;
        });
    }

    Image get(uint64_t exe, uint64_t object) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = live.find(exe);
        require(it != live.end() && it->second.count(object), "missing original code object");
        return it->second.at(object);
    }

    // Serialize removal with registration in case ROCr reuses the handles.
    template<typename Destroy>
    auto unload(uint64_t exe, Destroy destroy) {
        std::lock_guard<std::mutex> lock(mutex);
        auto status = destroy();
        if (!status) live.erase(exe);
        return status;
    }
};
}  // namespace wave_clock
