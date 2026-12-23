#include "../../common_hip/bench_timing.h"
#include <rocprim/device/device_histogram.hpp>
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/device/device_reduce.hpp>
#include <rocprim/device/device_scan.hpp>
#include "cases.h"
#include <fstream>
#include <iostream>

extern "C" __global__ void lt_begin() {}
extern "C" __global__ void lt_end() {}

struct Buffer {
    void* ptr = nullptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n) {
        BENCH_TIMING_CHECK(hipMalloc(&ptr, bytes));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { BENCH_TIMING_CHECK(hipFree(ptr)); }
    void describe(const char* name) const {
        std::cout << ",\"" << name << "\":\"0x" << std::hex << uintptr_t(ptr)
                  << std::dec << "\",\"" << name << "_bytes\":" << bytes;
    }
};

static hipError_t execute(const Case& c, void* work, size_t& bytes, uint32_t* in, uint32_t* out) {
    const size_t n = c.size;
    if (c.operation=="reduce")
        return rocprim::reduce(work,bytes,in,out,uint32_t(0),n,rocprim::plus<uint32_t>());
    if (c.operation=="inclusive_scan")
        return rocprim::inclusive_scan(work,bytes,in,out,n,rocprim::plus<uint32_t>());
    if (c.operation=="radix_sort_keys")
        return rocprim::radix_sort_keys(work,bytes,in,out,n,0,32);
    if (c.operation=="histogram_even")
        return rocprim::histogram_even(work,bytes,in,unsigned(n),out,257u,0u,256u);
    throw std::runtime_error("unknown device algorithm");
}

static void run(bench_timer_t& timer, const Case& c, int repeats, bool sweep) {
    const bool verify = bench_cpu_verify(), warm = bench_vector_add_warmup(!sweep);
    const auto data = generate(c);
    const auto expected = verify ? reference(c,data) : std::vector<uint32_t>();
    std::vector<uint32_t> actual(c.output_size());
    Buffer input(data.size()*sizeof(uint32_t)), output(actual.size()*sizeof(uint32_t));
    auto* in = static_cast<uint32_t*>(input.ptr);
    auto* out = static_cast<uint32_t*>(output.ptr);
    size_t required = 0;
    BENCH_TIMING_CHECK(execute(c,nullptr,required,in,out));
    Buffer workspace(std::max<size_t>(required,1));
    if (sweep) {
        std::cout << R"({"type":"info","size":)" << c.size << R"(,"operation":")" << c.operation << "\"";
        input.describe("input"); output.describe("output"); workspace.describe("workspace");
        std::cout << "}" << std::endl;
    }
    for (int i=0; i<repeats; ++i) {
        BENCH_TIMING_CHECK(hipMemcpy(in,data.data(),input.bytes,hipMemcpyHostToDevice));
        BENCH_TIMING_CHECK(hipMemset(out,0xff,output.bytes));
        BENCH_TIMING_CHECK(hipMemset(workspace.ptr,0,workspace.bytes));
        BENCH_TIMING_CHECK(hipDeviceSynchronize());
        if (warm) bench_warmer_run();
        if (sweep) {
            lt_begin<<<1,1>>>();
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
        }
        size_t available = workspace.bytes;
        bench_lap_begin(&timer,nullptr);
        BENCH_TIMING_CHECK(execute(c,workspace.ptr,available,in,out));
        auto lap = bench_lap_end(&timer,nullptr);
        if (sweep) {
            lt_end<<<1,1>>>();
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
        }
        if (verify) {
            BENCH_TIMING_CHECK(hipMemcpy(actual.data(),out,output.bytes,hipMemcpyDeviceToHost));
            if (actual != expected)
                throw std::runtime_error("CPU verification failed for " + c.tsv());
        }
        std::cout << R"({"type":"kernel","name":"rocprim::)" << c.operation << R"(","iter":)" << i
                  << R"(,"time_ms":)" << lap.gpu_ms << R"(,"host_time_ms":)" << lap.host_ms
                  << R"(,"params":{"size":)" << c.size << R"(,"operation":")" << c.operation
                  << R"(","vector_add_warmup":)" << (warm?"true":"false")
                  << R"(,"verification":")" << bench_verification_label("full") << "\"}}" << std::endl;
        if (!sweep)
            std::cout << R"({"type":"summary","total_time_ms":)" << lap.gpu_ms << "}" << std::endl;
    }
}

int main(int argc, char** argv) try {
    const bool sweep = argc != 1;
    int repeats = 1;
    std::vector<Case> plan;
    if (!sweep) plan.push_back(single_case());
    else {
        if (argc != 5 || std::string(argv[1]) != "--sweep" || std::string(argv[3]) != "--repeats")
            throw std::runtime_error("expected --sweep cases.tsv --repeats 7");
        repeats = std::stoi(argv[4]);
        if (repeats < 1 || std::to_string(repeats) != argv[4]) throw std::runtime_error("invalid repeats");
        std::ifstream in(argv[2]);
        std::string line;
        if (!std::getline(in,line) || line != "size\toperation")
            throw std::runtime_error("missing TSV header");
        while (std::getline(in,line)) plan.push_back(lookup(line));
        if (plan.empty() || !in.eof()) throw std::runtime_error("empty or unreadable sweep");
    }
    bench_timer_t timer;
    bench_timer_create(&timer);
    for (const auto& c : plan) run(timer,c,repeats,sweep);
    bench_timer_destroy(&timer);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
