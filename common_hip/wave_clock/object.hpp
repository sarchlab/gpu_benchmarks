#pragma once

#include "constants.hpp"
#include "images.hpp"
// ROCm 10.2 installs the trace dependencies alongside hsa_api_trace.h.
// Select that header's flat include layout only while reading the table.
#ifndef AMD_INTERNAL_BUILD
#define GPUBENCH_FLAT_ROCR_HEADERS
#define AMD_INTERNAL_BUILD
#endif
#include <hsa/hsa_api_trace.h>
#ifdef GPUBENCH_FLAT_ROCR_HEADERS
#undef AMD_INTERNAL_BUILD
#undef GPUBENCH_FLAT_ROCR_HEADERS
#endif
#include <hsa/hsa_ven_amd_loader.h>
#include <openssl/sha.h>

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

namespace wave_clock {

namespace fs = std::filesystem;
using std::string;
using Loader = hsa_ven_amd_loader_1_01_pfn_t;
using Packet = hsa_kernel_dispatch_packet_t;

inline void check(hsa_status_t status, const char *where) {
    if (status != HSA_STATUS_SUCCESS)
        throw std::runtime_error(string(where) + ": HSA status " + std::to_string(status));
}
#define HSA(func, ...) check((func)(__VA_ARGS__), #func)

inline string env(const char *key) {
    auto value = std::getenv(key);
    require(value && *value, "missing clock collector environment");
    return value;
}

inline string sha(const string &bytes) {
    static constexpr char hex[] = "0123456789abcdef";
    unsigned char buf[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size(), buf);
    string out;
    for (unsigned char c : buf) {
        out += hex[c >> 4];
        out += hex[c & 15];
    }
    return out;
}

using Load = decltype(hsa_executable_load_agent_code_object);

inline void pin(Images &images, hsa_executable_t exe, hsa_loaded_code_object_t co) {
    Loader loader{};
    HSA(hsa_system_get_major_extension_table, HSA_EXTENSION_AMD_LOADER, 1,
        sizeof(loader), &loader);
    auto info = loader.hsa_ven_amd_loader_loaded_code_object_get_info;
    uint32_t storage = 0;
    HSA(info, co, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_TYPE, &storage);
    if (storage == HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_MEMORY) {
        uint64_t base = 0, length = 0;
        HSA(info, co, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_BASE, &base);
        HSA(info, co, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_SIZE, &length);
        images.memory(exe.handle, co.handle, reinterpret_cast<const void *>(base), length);
    } else {
        require(storage == HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_FILE,
                "unknown code object storage");
        int fd = -1;
        HSA(info, co, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_FILE, &fd);
        images.file(exe.handle, co.handle, fd);
    }
}

// Load addresses and relocation deltas become valid after freeze. Resolve
// only the selected descriptor here, without touching the reader's memory.
struct Source {
    Loader *loader;
    uint64_t object;
    Images &images;
    Images::Image bytes{};
    uint64_t descriptor = 0;
    hsa_executable_t exe{};
    hsa_loaded_code_object_t selected{};

    static hsa_status_t locate(hsa_executable_t, hsa_loaded_code_object_t co, void *data) {
        auto &src = *static_cast<Source *>(data);
        auto info = src.loader->hsa_ven_amd_loader_loaded_code_object_get_info;
        uint64_t base = 0, length = 0;
        int64_t delta = 0;
        if (info(co, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_BASE, &base) ||
            info(co, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_SIZE, &length))
            return HSA_STATUS_ERROR;
        if (src.object < base || src.object-base >= length) return HSA_STATUS_SUCCESS;
        if (src.selected.handle ||
            info(co, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_DELTA, &delta))
            return HSA_STATUS_ERROR;
        src.descriptor = src.object - delta;
        src.selected = co;
        return HSA_STATUS_SUCCESS;
    }

    void read() {
        HSA(loader->hsa_ven_amd_loader_query_executable,
            reinterpret_cast<void *>(object), &exe);
        HSA(loader->hsa_ven_amd_loader_executable_iterate_loaded_code_objects,
            exe, locate, this);
        require(selected.handle, "kernel descriptor outside loaded objects");
        bytes = images.get(exe.handle, selected.handle);
    }

    fs::path prepare(const string &source, const string &arch, const fs::path &dir) {
        auto id = std::to_string(descriptor);
        auto index = dir / (source + "-" + id + "-" + env("GPUBENCH_CLOCK_GENERATOR") + ".idx");
        if (fs::exists(index)) return index;
        static std::mutex stage;
        std::lock_guard<std::mutex> lock(stage);
        if (fs::exists(index)) return index;
        string path = env("GPUBENCH_CLOCK_TMP") + "/" + source + ".co";
        std::ofstream out(path, std::ios::binary);
        out.write(bytes->data(), bytes->size());
        out.close();
        require(out.good(), "cannot stage input code object");
        string py = env("GPUBENCH_CLOCK_PYTHON"), script = env("GPUBENCH_CLOCK_SCRIPT");
        const char *args[] = {py.c_str(), script.c_str(), path.c_str(), id.c_str(),
                              arch.c_str(), dir.c_str(), nullptr};
        pid_t pid;
        require(posix_spawn(&pid, py.c_str(), nullptr, nullptr,
                            const_cast<char **>(args), environ) == 0, "instrumentation spawn failed");
        int status = 0;
        pid_t result;
        do { result = waitpid(pid, &status, 0); } while (result < 0 && errno == EINTR);
        fs::remove(path);
        require(result == pid && WIFEXITED(status) && !WEXITSTATUS(status),
                "clock instrumentation failed");
        return index;
    }
};

struct Kernel {
    string binary, digest, symbol;
    uint32_t copied = 0, original = 0, offset = 0, size = 0, alignment = 0;
    uint64_t object = 0;
    hsa_executable_t exe{};
    hsa_code_object_reader_t reader{};
    uint64_t original_executable = 0, src_base = 0, dst_base = 0, seen = 0;
    std::map<uint64_t, uint64_t> constants;

    void load(Source src, const string &arch, hsa_agent_t agent, Load *load_agent) {
        src.read();
        fs::path dir(env("GPUBENCH_CLOCK_OBJECTS"));
        auto source = sha(*src.bytes);
        std::ifstream index(src.prepare(source, arch, dir));
        string saved_source, saved_arch, generator;
        uint64_t descriptor;
        index >> saved_source >> descriptor >> saved_arch >> generator >> digest
              >> copied >> original >> offset >> size >> alignment >> symbol;
        require(index && saved_source == source && descriptor == src.descriptor &&
                saved_arch == arch && generator == env("GPUBENCH_CLOCK_GENERATOR") &&
                digest.size() == 64 && digest.find_first_not_of("0123456789abcdef") == string::npos &&
                copied <= original && original < (1u << 20) && offset == ((original+15u) & ~15u) &&
                size == offset+sizeof(Trailer) && alignment >= 16 && alignment <= 4096 &&
                !(alignment & (alignment-1)), "bad clock object index");
        while (index >> std::ws && !index.eof()) {
            uint64_t start, length;
            require((index >> start >> length) && length && length <= UINT64_MAX-start &&
                    constants.emplace(start, length).second, "invalid constant index");
        }
        std::ifstream stream(dir / (digest+".hsaco"), std::ios::binary);
        binary.assign(std::istreambuf_iterator<char>(stream), {});
        require(!binary.empty() && sha(binary) == digest, "clock object checksum mismatch");
        HSA(hsa_code_object_reader_create_from_memory, binary.data(), binary.size(), &reader);
        HSA(hsa_executable_create_alt, HSA_PROFILE_BASE,
            HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &exe);
        // Use the saved loader directly. The clone already owns its bytes.
        HSA(load_agent, exe, agent, reader, nullptr, nullptr);
        HSA(hsa_executable_freeze, exe, nullptr);
        hsa_executable_symbol_t sym{};
        HSA(hsa_executable_get_symbol_by_name, exe, symbol.c_str(), &agent, &sym);
        HSA(hsa_executable_symbol_get_info, sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &object);
        uint32_t actual = 0;
        HSA(hsa_executable_symbol_get_info, sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &actual);
        require(object && actual == size, "loaded kernel descriptor mismatch");
        original_executable = src.exe.handle;
        // The ordinary rewriter preserves the descriptor and data offsets.
        // Relinked assembly kernels have no external constants.
        if (!constants.empty()) {
            require(src.object >= descriptor && object >= descriptor, "invalid image load offset");
            src_base = src.object - descriptor;
            dst_base = object - descriptor;
        }
    }

    void release(decltype(hsa_executable_destroy) *destroy) {
        HSA(destroy, exe);
        HSA(hsa_code_object_reader_destroy, reader);
    }
};
}  // namespace wave_clock
