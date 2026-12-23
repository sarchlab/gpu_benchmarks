#include "../../common_hip/bench_timing.h"
#include <miopen/miopen.h>
#include "cases.h"
#include "selection.h"
#include <fstream>
#include <iostream>
#include <memory>

extern "C" __global__ void lt_begin() {}
extern "C" __global__ void lt_end() {}

static void check(miopenStatus_t status, const char* api) {
    if (status != miopenStatusSuccess)
        throw std::runtime_error(std::string(api) + " failed: " + miopenGetErrorString(status));
}
#define DNN(fn, ...) check(fn(__VA_ARGS__), #fn)

struct Tensor {
    miopenTensorDescriptor_t desc{};
    Tensor() { DNN(miopenCreateTensorDescriptor, &desc); }
    ~Tensor() { miopenDestroyTensorDescriptor(desc); }
    Tensor(const Tensor&) = delete;
    void set(int outer, int channels, int dims, int edge) {
        int lengths[] = {outer, channels, edge, edge, edge}, strides[5]{};
        int stride = 1;
        for (int i=dims+1; i>=0; --i) {
            strides[i] = stride;
            stride *= lengths[i];
        }
        DNN(miopenSetTensorDescriptor, desc, miopenFloat, dims+2, lengths, strides);
    }
};

struct Descriptors {
    Tensor x, y, weights;
    miopenConvolutionDescriptor_t conv{};
    explicit Descriptors(const Case& c) {
        x.set(1, c.channels(), c.dims(), c.size);
        y.set(1, c.outputs(), c.dims(), c.size);
        if (c.bn()) {
            DNN(miopenDeriveBNTensorDescriptor, weights.desc, x.desc, miopenBNSpatial);
            return;
        }
        weights.set(c.outputs(), c.channels(), c.dims(), c.kernel_size);
        const int pad = c.kernel_size/2, pads[] = {pad,pad,pad}, ones[] = {1,1,1};
        DNN(miopenCreateConvolutionDescriptor, &conv);
        DNN(miopenInitConvolutionNdDescriptor, conv, c.dims(), pads, ones, ones, miopenConvolution);
    }
    ~Descriptors() { if (conv) miopenDestroyConvolutionDescriptor(conv); }
};

static const char* algorithm(miopenConvAlgorithm_t a) {
    switch (a) {
    case miopenConvolutionAlgoDirect: return "direct";
    case miopenConvolutionAlgoImplicitGEMM: return "implicit_gemm";
    case miopenConvolutionAlgoGEMM: return "gemm";
    case miopenConvolutionAlgoWinograd: return "winograd";
    case miopenConvolutionAlgoFFT: return "fft";
    default: throw std::runtime_error("unknown MIOpen algorithm");
    }
}

static Catalog enumerate(miopenHandle_t handle, const Case& series) {
    Catalog catalog;
    for (const auto& c : cases) {
        if (c.solver != series.solver || c.operation != series.operation || c.kernel_size != series.kernel_size) continue;
        Descriptors t(c);
        size_t count = 0;
        DNN(miopenConvolutionForwardGetSolutionCount, handle, t.weights.desc, t.x.desc,
            t.conv, t.y.desc, &count);
        if (!count) throw std::runtime_error("no solution for " + c.tsv());
        std::vector<miopenConvSolution_t> candidates(count);
        DNN(miopenConvolutionForwardGetSolution, handle, t.weights.desc, t.x.desc, t.conv,
            t.y.desc, candidates.size(), &count, candidates.data());
        for (size_t i=0; i<count; ++i) {
            const auto& s = candidates[i];
            catalog[c.size].push_back({algorithm(s.algorithm), s.solution_id, s.workspace_size});
        }
    }
    return catalog;
}

template<class T = float>
struct Buffer {
    T* ptr = nullptr;
    size_t bytes;
    explicit Buffer(size_t count) : bytes(count*sizeof(T)) {
        if (bytes) BENCH_TIMING_CHECK(hipMalloc(&ptr, bytes));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) BENCH_TIMING_CHECK(hipFree(ptr)); }
    std::vector<T> fill(int seed, float shift=0) {
        std::vector<T> data(bytes/sizeof(T));
        for (size_t i=0; i<data.size(); ++i) data[i] = value(i, seed)+shift;
        if (bytes) BENCH_TIMING_CHECK(hipMemcpy(ptr, data.data(), bytes, hipMemcpyHostToDevice));
        return data;
    }
    void describe(const char* name) const {
        std::cout << ",\"" << name << "\":\"0x" << std::hex << uintptr_t(ptr)
                  << std::dec << "\",\"" << name << "_bytes\":" << bytes;
    }
};

static void run(miopenHandle_t handle, bench_timer_t& timer, const Case& c, const Solution& s,
                int repeats, bool sweep) {
    Descriptors t(c);
    if (!c.bn())
        DNN(miopenConvolutionForwardCompileSolution, handle, t.weights.desc, t.x.desc,
            t.conv, t.y.desc, s.id);

    const int volume = c.spatial(c.size), channels = c.bn() ? c.channels() : 0;
    Buffer<> x(c.channels()*volume), y(c.outputs()*volume);
    Buffer<> w(c.outputs()*c.channels()*c.spatial(c.kernel_size));
    Buffer<> scale(channels), bias(channels), mean(channels), variance(channels);
    Buffer<uint8_t> workspace(s.workspace);
    const auto input = x.fill(1), weights = w.fill(2);
    if (c.bn()) {
        scale.fill(3,1); bias.fill(4); mean.fill(5); variance.fill(6,1);
    }
    const bool verify = bench_cpu_verify(), warm = bench_vector_add_warmup(!sweep);
    const auto expected = verify ? reference(c,input,weights) : std::vector<double>();
    std::vector<float> actual(c.outputs()*volume);
    if (sweep) {
        std::cout << R"({"type":"info",)" << c.json() << R"(,"algorithm":")" << s.algorithm
                  << R"(","solution_id":)" << s.id << R"(,"fallback":)"
                  << (s.id!=c.preferred_id() ? "true" : "false");
        x.describe("x"); y.describe("y"); w.describe("w"); workspace.describe("workspace");
        scale.describe("scale"); bias.describe("bias"); mean.describe("mean"); variance.describe("variance");
        std::cout << "}" << std::endl;
    }
    float alpha = 1, beta = 0;
    for (int rep=0; rep<repeats; ++rep) {
        BENCH_TIMING_CHECK(hipMemset(y.ptr, 0, y.bytes));
        BENCH_TIMING_CHECK(hipDeviceSynchronize());
        if (warm) bench_warmer_run();
        if (sweep) {
            lt_begin<<<1,1>>>();
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
        }
        bench_lap_begin(&timer, nullptr);
        if (c.bn()) {
            DNN(miopenBatchNormalizationForwardInference, handle, miopenBNSpatial, &alpha, &beta,
                t.x.desc, x.ptr, t.y.desc, y.ptr, t.weights.desc, scale.ptr, bias.ptr, mean.ptr,
                variance.ptr, epsilon);
        } else {
            DNN(miopenConvolutionForwardImmediate, handle, t.weights.desc, w.ptr, t.x.desc, x.ptr,
                t.conv, t.y.desc, y.ptr, workspace.ptr, workspace.bytes, s.id);
        }
        auto lap = bench_lap_end(&timer, nullptr);
        if (sweep) {
            lt_end<<<1,1>>>();
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
        }
        if (verify) {
            BENCH_TIMING_CHECK(hipMemcpy(actual.data(), y.ptr, y.bytes, hipMemcpyDeviceToHost));
            for (size_t i=0; i<actual.size(); ++i)
                if (!(std::abs(actual[i]-expected[i]) <= 1e-5*(1+std::abs(expected[i]))))
                    throw std::runtime_error("verification failed for " + c.tsv() + " index " +
                        std::to_string(i) + " got " + std::to_string(actual[i]) +
                        " expected " + std::to_string(expected[i]));
        }
        std::cout << R"({"type":"kernel","name":")" << c.api() << R"(","iter":)" << rep
                  << R"(,"time_ms":)" << lap.gpu_ms << R"(,"host_time_ms":)" << lap.host_ms
                  << R"(,"params":{)" << c.json() << R"(,"vector_add_warmup":)" << (warm?"true":"false")
                  << R"(,"verification":")" << bench_verification_label("full") << "\"}}" << std::endl;
        if (!sweep)
            std::cout << R"({"type":"summary","total_time_ms":)" << lap.gpu_ms << "}" << std::endl;
    }
}

int main(int argc, char** argv) try {
    const bool sweep = argc != 1, list = argc==3 && std::string(argv[1])=="--solutions";
    int repeats = 1;
    std::vector<Case> plan;
    if (!sweep) plan.push_back(single_case());
    else {
        if (!list) {
            if (argc != 5 || std::string(argv[1]) != "--sweep" || std::string(argv[3]) != "--repeats")
                throw std::runtime_error("expected --solutions cases.tsv or --sweep cases.tsv --repeats 7");
            repeats = std::stoi(argv[4]);
            if (repeats < 1 || std::to_string(repeats) != argv[4]) throw std::runtime_error("invalid repeats");
        }
        std::ifstream in(argv[2]);
        std::string line;
        if (!std::getline(in,line) || line != "size\toperation\tkernel_size\tsolver")
            throw std::runtime_error("missing TSV header");
        while (std::getline(in,line)) plan.push_back(lookup(line));
        if (plan.empty() || !in.eof()) throw std::runtime_error("empty or unreadable sweep");
    }

    miopenHandle_t handle;
    DNN(miopenCreate, &handle);
    bench_timer_t timer;
    bench_timer_create(&timer);
    std::map<std::pair<std::string,int>,Catalog> catalogs;
    for (const auto& c : plan) {
        Solution s{"bn_spatial",0,0};
        if (!c.bn()) {
            auto& catalog = catalogs[{c.operation, c.kernel_size}];
            if (catalog.empty()) catalog = enumerate(handle, c);
            s = select_solution(catalog, c.size, c.solver, c.preferred_id());
            if (list) {
                for (const auto& candidate : catalog.at(c.size))
                    std::cout << c.tsv() << '\t' << candidate.algorithm << '\t' << candidate.id
                              << '\t' << candidate.workspace << '\t' << (s.id==candidate.id) << '\n';
            }
        }
        if (!list) run(handle, timer, c, s, repeats, sweep);
    }
    bench_timer_destroy(&timer);
    DNN(miopenDestroy, handle);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
