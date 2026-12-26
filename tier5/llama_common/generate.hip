// The host prepares the complete multi-step launch sequence before warming.
// No Python calls, CPU token decisions or host transfers during generation.
#include "../../common_hip/cdna_arch.h"
#include "../../common_hip/bench_warmup.h"
#include <cstring>
#include <vector>

#define HIP(call) BENCH_WARMUP_CHECK(call)

extern "C" __global__ void lt_begin() {}
extern "C" __global__ void lt_end() {}

struct Buffer {
    void *ptr;
    size_t bytes;
    bool clear;
};

struct Launch {
    hipFunction_t fn;
    dim3 blocks, threads;
    unsigned lds;
    std::vector<unsigned char> args;

    void run() {
        size_t size = args.size();
        void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, args.data(),
                          HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
        HIP(hipModuleLaunchKernel(fn, blocks.x, blocks.y, blocks.z, threads.x,
                                  threads.y, threads.z, lds, nullptr, nullptr, config));
    }
};

struct Sequence {
    std::vector<Buffer> buffers;
    std::vector<hipModule_t> modules;
    std::vector<Launch> launches;
};

extern "C" {
Sequence *create_sequence() {
    hipDeviceProp_t props{};
    HIP(hipGetDeviceProperties(&props, 0));
    if (!bench_cdna_arch(props.gcnArchName) || props.warpSize != 64) {
        std::fputs("requires gfx942 or gfx950 wave64\n", stderr);
        std::exit(EXIT_FAILURE);
    }
    if (bench_vector_add_warmup()) bench_warmer_init();
    return new Sequence;
}

void *new_buffer(Sequence *seq, size_t bytes, const void *data, int clear) {
    void *ptr = nullptr;
    HIP(hipMalloc(&ptr, bytes));
    if (data) HIP(hipMemcpy(ptr, data, bytes, hipMemcpyHostToDevice));
    seq->buffers.push_back({ptr, bytes, clear != 0});
    return ptr;
}

hipModule_t load_module(Sequence *seq, const void *elf) {
    hipModule_t module = nullptr;
    HIP(hipModuleLoadData(&module, elf));
    seq->modules.push_back(module);
    return module;
}

void add_launch(Sequence *seq, hipModule_t module, const char *symbol,
                unsigned gx, unsigned gy, unsigned gz,
                unsigned tx, unsigned ty, unsigned tz,
                unsigned lds, const unsigned char *args, size_t size) {
    hipFunction_t fn = nullptr;
    HIP(hipModuleGetFunction(&fn, module, symbol));
    seq->launches.push_back({fn, dim3(gx/tx, gy/ty, gz/tz), dim3(tx, ty, tz),
                             lds, std::vector<unsigned char>(args, args+size)});
}

void generate(Sequence *seq) {
    for (auto &b : seq->buffers)
        if (b.clear) HIP(hipMemset(b.ptr, 0, b.bytes));
    HIP(hipDeviceSynchronize());
    if (bench_vector_add_warmup()) bench_warmer_run();
    lt_begin<<<1, 1>>>();
    HIP(hipDeviceSynchronize());
    for (auto &launch : seq->launches) launch.run();
    HIP(hipDeviceSynchronize());
    lt_end<<<1, 1>>>();
    HIP(hipDeviceSynchronize());
}

void download(void *dst, void *ptr, size_t bytes) {
    HIP(hipMemcpy(dst, ptr, bytes, hipMemcpyDeviceToHost));
}

void destroy_sequence(Sequence *seq) {
    for (auto m : seq->modules) HIP(hipModuleUnload(m));
    for (auto &b : seq->buffers) HIP(hipFree(b.ptr));
    delete seq;
}
}
