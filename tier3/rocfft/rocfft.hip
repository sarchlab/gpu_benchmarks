#include "../../common_hip/bench_timing.h"
#include <rocfft/rocfft.h>
#include "cases.h"
#include <fstream>
#include <iostream>

extern "C" __global__ void lt_begin() {}
extern "C" __global__ void lt_end() {}

static void check(rocfft_status s, const char* call) {
    if (s != rocfft_status_success)
        throw std::runtime_error(std::string(call) + " failed, status " + std::to_string(int(s)));
}
#define FFT(fn, ...) check(fn(__VA_ARGS__), #fn)

struct Buffer {
    void* ptr = nullptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n) {
        if (bytes) BENCH_TIMING_CHECK(hipMalloc(&ptr, bytes));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) BENCH_TIMING_CHECK(hipFree(ptr)); }
    void describe(const char* name) const {
        std::cout << ",\"" << name << "\":\"0x" << std::hex << uintptr_t(ptr)
                  << std::dec << "\",\"" << name << "_bytes\":" << bytes;
    }
};

static void run(bench_timer_t& timer, const Case& c, int repeats, bool sweep) {
    std::vector<size_t> lengths(c.rank,c.size);
    rocfft_plan plan;
    FFT(rocfft_plan_create, &plan, rocfft_placement_notinplace, rocfft_transform_type_complex_forward,
        rocfft_precision_single, c.rank, lengths.data(), c.batch_count, nullptr);
    rocfft_execution_info info;
    FFT(rocfft_execution_info_create, &info);
    size_t work_size = 0;
    FFT(rocfft_plan_get_work_buffer_size, plan, &work_size);
    const size_t count = c.volume()*c.batch_count;
    Buffer input(count*sizeof(float2)), output(count*sizeof(float2)), workspace(work_size);
    if (work_size) FFT(rocfft_execution_info_set_work_buffer, info, workspace.ptr, work_size);
    std::vector<float2> data(count), actual(count);
    for (size_t i=0; i<count; ++i) data[i] = make_float2(value(i,1), value(i,2));
    const bool verify = bench_cpu_verify(), warm = bench_vector_add_warmup(!sweep);
    const auto expected = verify ? reference(c) : std::vector<Complex>();
    if (sweep) {
        std::cout << R"({"type":"info",)" << c.json();
        input.describe("input"); output.describe("output"); workspace.describe("workspace");
        std::cout << "}" << std::endl;
    }
    for (int i=0; i<repeats; ++i) {
        // rocFFT may use the input for temporary storage in an out-of-place plan.
        BENCH_TIMING_CHECK(hipMemcpy(input.ptr, data.data(), input.bytes, hipMemcpyHostToDevice));
        BENCH_TIMING_CHECK(hipMemset(output.ptr, 0xff, output.bytes));
        if (work_size) BENCH_TIMING_CHECK(hipMemset(workspace.ptr, 0, work_size));
        BENCH_TIMING_CHECK(hipDeviceSynchronize());
        if (warm) bench_warmer_run();
        if (sweep) {
            lt_begin<<<1,1>>>();
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
        }
        void* in[] = {input.ptr};
        void* out[] = {output.ptr};
        bench_lap_begin(&timer, nullptr);
        FFT(rocfft_execute, plan, in, out, info);
        auto lap = bench_lap_end(&timer, nullptr);
        if (sweep) {
            lt_end<<<1,1>>>();
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
        }
        if (verify) {
            BENCH_TIMING_CHECK(hipMemcpy(actual.data(), output.ptr, output.bytes, hipMemcpyDeviceToHost));
            for (size_t j=0; j<count; ++j) {
                const Complex got(actual[j].x, actual[j].y);
                const double tol = 5e-5*(1+std::sqrt(c.volume())+std::abs(expected[j]));
                if (!(std::abs(got-expected[j]) <= tol))
                    throw std::runtime_error("verification failed for " + c.tsv() +
                                             " at output " + std::to_string(j));
            }
        }
        std::cout << R"({"type":"kernel","name":"rocfft_execute","iter":)" << i
                  << R"(,"time_ms":)" << lap.gpu_ms << R"(,"host_time_ms":)" << lap.host_ms
                  << R"(,"params":{)" << c.json() << R"(,"vector_add_warmup":)" << (warm?"true":"false")
                  << R"(,"verification":")" << bench_verification_label("full") << "\"}}" << std::endl;
        if (!sweep)
            std::cout << R"({"type":"summary","total_time_ms":)" << lap.gpu_ms << "}" << std::endl;
    }
    FFT(rocfft_execution_info_destroy, info);
    FFT(rocfft_plan_destroy, plan);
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
        if (!std::getline(in,line) || line != "size\trank\tbatch_count")
            throw std::runtime_error("missing TSV header");
        while (std::getline(in,line)) plan.push_back(lookup(line));
        if (plan.empty() || !in.eof()) throw std::runtime_error("empty or unreadable sweep");
    }
    FFT(rocfft_setup);
    bench_timer_t timer;
    bench_timer_create(&timer);
    for (const auto& c : plan) run(timer,c,repeats,sweep);
    bench_timer_destroy(&timer);
    FFT(rocfft_cleanup);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
