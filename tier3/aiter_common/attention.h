#pragma once

#include "../../common_hip/bench_timing.h"
#include <hip/hip_bfloat16.h>
#include "attention_ref.h"
#include <fstream>
#include <iostream>
#include <string>

namespace attention {

alignas(16) static const unsigned char image[] = {
#include "object.inc"
};

// Both AITER assembly ABIs pad each pointer or scalar to 16 bytes.
template<class T>
struct alignas(16) Arg {
    T value;
};
static_assert(sizeof(Arg<void*>) == 16 && sizeof(Arg<float>) == 16);

template<class T>
struct Buffer {
    T* ptr = nullptr;
    size_t count;
    explicit Buffer(size_t n) : count(n) {
        if (n) BENCH_TIMING_CHECK(hipMalloc(&ptr, n * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) BENCH_TIMING_CHECK(hipFree(ptr)); }
    void upload(const std::vector<T>& data) {
        if (count != data.size()) throw std::runtime_error("invalid tensor size");
        BENCH_TIMING_CHECK(hipMemcpy(ptr, data.data(), count*sizeof(T), hipMemcpyHostToDevice));
    }
};

struct Tensors {
    Buffer<hip_bfloat16> q, k, v, out;
    Buffer<int32_t> table, lengths;

    explicit Tensors(const Shape& s)
        : q(s.q_elements()), k(s.kv_elements()), v(s.kv_elements()), out(s.q_elements()),
          table(s.paged ? s.batch*s.pages() : 0), lengths(s.paged ? s.batch : 0) {
        std::vector<hip_bfloat16> input(q.count);
        for (int i=0; i<s.q_elements(); ++i) input[i] = hip_bfloat16(value(i, 1));
        q.upload(input);
        if (s.paged) {
            std::vector<int32_t> blocks(table.count);
            for (int b=0; b<s.batch; ++b)
                for (int p=0; p<s.pages(); ++p) blocks[b*s.pages()+p] = s.physical(b,p);
            table.upload(blocks);
            lengths.upload(std::vector<int32_t>(s.batch, s.tokens));
        }
        for (bool key : {true, false}) {
            input.assign(k.count, hip_bfloat16(0.0f));
            const int width = s.kv_heads*dim;
            for (int b=0; b<s.batch; ++b)
                for (int t=0; t<s.tokens; ++t)
                    for (int d=0; d<width; ++d) {
                        const int i = (b*s.tokens+t)*width+d;
                        const int j = s.paged ? s.cache_index(b,t,d,key) : i;
                        input[j] = hip_bfloat16(value(i, key ? 2 : 3));
                    }
            (key ? k : v).upload(input);
        }
    }

    void verify(const Shape& s) const {
        std::vector<hip_bfloat16> row(heads*dim);
        for (int b=0; b<s.batch; ++b) {
            for (int r=0; r<s.queries(); ++r) {
                if (r != 0 && r != s.queries()/2 && r != s.queries()-1) continue;
                const auto ptr = out.ptr+(b*s.queries()+r)*heads*dim;
                BENCH_TIMING_CHECK(hipMemcpy(row.data(), ptr, row.size()*sizeof(hip_bfloat16),
                                            hipMemcpyDeviceToHost));
                for (int h=0; h<heads; ++h) {
                    const auto ref = s.reference(b,r,h);
                    for (int d=0; d<dim; ++d) {
                        const float got = float(row[h*dim+d]);
                        if (!(std::abs(got-ref[d]) <= 0.015*(1+std::abs(ref[d])))) {
                            throw std::runtime_error("verification failed at batch " + std::to_string(b) +
                                ", row " + std::to_string(r) + ", head " + std::to_string(h) +
                                ", dimension " + std::to_string(d) + ": got " + std::to_string(got) +
                                ", expected " + std::to_string(ref[d]));
                        }
                    }
                }
            }
        }
    }
};

struct Case { int length, extent; };

inline Case lookup(const std::string& line) {
    static const Case cases[] = {
#include "cases.inc"
    };
    for (const auto& c : cases)
        if (std::to_string(c.length) + "\t" + std::to_string(c.extent) == line) return c;
    throw std::runtime_error("configuration outside the workload manifest");
}

inline std::string param(const std::string& name, const char* fallback) {
    const char* v = std::getenv(("BENCH_PARAM_" + name).c_str());
    return v ? v : fallback;
}

template<class Kernel>
int execute(int argc, char** argv) try {
    std::vector<Case> plan;
    const std::string scale = Kernel::scale, axis = Kernel::axis;
    int repeats = 1;
    const bool sweep = argc != 1;
    if (!sweep) {
        plan.push_back(lookup(param(scale, "128") + "\t" + param(axis, "1")));
    } else {
        if (argc != 5 || std::string(argv[1]) != "--sweep" || std::string(argv[3]) != "--repeats")
            throw std::runtime_error("expected --sweep cases.tsv --repeats 7");
        repeats = std::stoi(argv[4]);
        if (repeats < 1 || std::to_string(repeats) != argv[4]) throw std::runtime_error("invalid repeats");
        std::ifstream in(argv[2]);
        std::string line;
        if (!std::getline(in, line) || line != scale+"\t"+axis)
            throw std::runtime_error("missing TSV header");
        while (std::getline(in, line)) plan.push_back(lookup(line));
        if (plan.empty() || !in.eof()) throw std::runtime_error("empty or unreadable sweep");
    }
    hipModule_t module;
    hipFunction_t function;
    BENCH_TIMING_CHECK(hipModuleLoadData(&module, image));
    BENCH_TIMING_CHECK(hipModuleGetFunction(&function, module, Kernel::symbol));
    bench_timer_t timer;
    bench_timer_create(&timer);
    const bool warm = bench_vector_add_warmup(!sweep);
    for (const auto c : plan) {
        const Shape s = Kernel::shape(c);
        Tensors tensors(s);
        auto args = Kernel::arguments(s, tensors);
        size_t bytes = sizeof(args);
        void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE,
                          &bytes, HIP_LAUNCH_PARAM_END};
        const dim3 grid = Kernel::grid(s);
        for (int i=0; i<repeats; ++i) {
            BENCH_TIMING_CHECK(hipMemset(tensors.out.ptr, 0, tensors.out.count*sizeof(hip_bfloat16)));
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
            if (warm) bench_warmer_run();
            bench_lap_begin(&timer, nullptr);
            BENCH_TIMING_CHECK(hipModuleLaunchKernel(function, grid.x, grid.y, grid.z,
                                                    Kernel::block, 1, 1, 0, nullptr, nullptr, config));
            auto lap = bench_lap_end(&timer, nullptr);
            if (bench_cpu_verify()) tensors.verify(s);
            std::cout << R"({"type":"kernel","name":")" << Kernel::name << R"(","iter":)" << i
                      << R"(,"time_ms":)" << lap.gpu_ms << R"(,"host_time_ms":)" << lap.host_ms
                      << ",\"params\":{\"" << scale << "\":" << c.length << ",\"" << axis << "\":" << c.extent
                      << R"(,"vector_add_warmup":)" << (warm?"true":"false")
                      << R"(,"verification":")" << bench_verification_label(s.paged?"full":"sampled")
                      << "\"}}" << std::endl;
            if (!sweep)
                std::cout << R"({"type":"summary","total_time_ms":)" << lap.gpu_ms << "}" << std::endl;
        }
    }
    bench_timer_destroy(&timer);
    BENCH_TIMING_CHECK(hipModuleUnload(module));
    return 0;
} catch (const std::exception& e) {
    std::cerr << Kernel::name << ": " << e.what() << '\n';
    return 1;
}
} // namespace attention
