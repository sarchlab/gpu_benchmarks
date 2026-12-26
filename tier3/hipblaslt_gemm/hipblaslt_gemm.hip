#include "../../common_hip/bench_timing.h"
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp8.h>
#include <hipblaslt/hipblaslt.h>

#include "cases.h"
#include <fstream>
#include <iostream>
#include <vector>

static void check(hipblasStatus_t s, const char* call) {
    if (s != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(call) + " returned status " + std::to_string(int(s)));
}

#define LT(fn, ...) check(fn(__VA_ARGS__), #fn)
#define HIP(call) BENCH_TIMING_CHECK(call)

// Sweep-mode boundaries for rocprofv3. They are excluded from both timers.
extern "C" __global__ void lt_begin() {}
extern "C" __global__ void lt_end() {}

#ifdef GPUBENCH_GFX950
using InputFp8 = __hip_fp8_e4m3;
constexpr auto input_fp8 = HIP_R_8F_E4M3;
#else
using InputFp8 = __hip_fp8_e4m3_fnuz;
constexpr auto input_fp8 = HIP_R_8F_E4M3_FNUZ;
#endif

struct Buffer {
    void* ptr = nullptr;
    size_t bytes;
    explicit Buffer(size_t size) : bytes(size) {
        if (bytes) HIP(hipMalloc(&ptr, bytes));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) HIP(hipFree(ptr)); }

    template<class T> void fill(int seed) {
        std::vector<T> data(bytes / sizeof(T));
        for (size_t i = 0; i < data.size(); i++) data[i] = T(value(i, seed));
        HIP(hipMemcpy(ptr, data.data(), bytes, hipMemcpyHostToDevice));
    }

    void fill(hipDataType type, int seed) {
        if (type == HIP_R_32F) fill<float>(seed);
        else if (type == HIP_R_16F) fill<__half>(seed);
        else if (type == HIP_R_16BF) fill<hip_bfloat16>(seed);
        else fill<InputFp8>(seed);
    }

    void describe(const char* name) const {
        std::cout << ",\"" << name << "\":\"0x" << std::hex << uintptr_t(ptr)
                  << std::dec << "\",\"" << name << "_bytes\":" << bytes;
    }
};

struct Layout {
    hipblasLtMatrixLayout_t desc{};
    Layout(hipDataType type, int rows, int cols, int batch) {
        // Row-major data represents its transpose in column-major storage.
        LT(hipblasLtMatrixLayoutCreate, &desc, type, cols, rows, cols);
        if (batch > 1) {
            int64_t stride = int64_t(rows)*cols;
            LT(hipblasLtMatrixLayoutSetAttribute, desc, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
               &batch, sizeof(batch));
            LT(hipblasLtMatrixLayoutSetAttribute, desc, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
               &stride, sizeof(stride));
        }
    }
    ~Layout() { hipblasLtMatrixLayoutDestroy(desc); }
};

struct Operation {
    hipblasLtMatmulDesc_t desc{};
    hipblasLtMatmulPreference_t pref{};
    Operation() {
        LT(hipblasLtMatmulDescCreate, &desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        LT(hipblasLtMatmulPreferenceCreate, &pref);
    }
    template<class T>
    void set(hipblasLtMatmulDescAttributes_t attr, T val) {
        LT(hipblasLtMatmulDescSetAttribute, desc, attr, &val, sizeof(val));
    }
    ~Operation() {
        hipblasLtMatmulPreferenceDestroy(pref);
        hipblasLtMatmulDescDestroy(desc);
    }
};

template<class T>
static void verify(const Case& c, const Buffer& out, float tol) {
    auto [m,n,k] = c.dimensions();
    std::vector<T> row(n);
    for (int batch=0; batch<c.batch_count; ++batch) {
        for (int i : {0, m/2, m-1}) {
            HIP(hipMemcpy(row.data(), static_cast<T*>(out.ptr)+(batch*m+i)*n,
                          n*sizeof(T), hipMemcpyDeviceToHost));
            for (int j : {0, n/2, n-1}) {
                float got = float(row[j]);
                float ref = reference(c,batch,i,j);
                if (!std::isfinite(got) || std::abs(got-ref) > tol*(1+std::abs(ref))) {
                    fprintf(stderr,"verification failed batch=%d row=%d col=%d got=%g ref=%g\n",
                            batch,i,j,got,ref);
                    throw std::runtime_error("CPU verification failed");
                }
            }
        }
    }
}

static void run(hipblasLtHandle_t handle, bench_timer_t& timer, const Case& c, int reps, bool sweep) {
    auto [m,n,k] = c.dimensions();
    const int batches = c.batch_count;
    const bool fp8 = c.dtype == "fp8", bias = c.epilogue != "none";
    const bool ta = c.transpose[0]=='T', tb = c.transpose[1]=='T';
    const hipDataType output = c.dtype == "fp32" ? HIP_R_32F :
                               c.dtype == "bf16" ? HIP_R_16BF : HIP_R_16F;
    const hipDataType input = fp8 ? input_fp8 : output;
    const size_t dst = output == HIP_R_32F ? 4 : 2, src = fp8 ? 1 : dst;
    const float alpha = 1, beta = 0;
    Buffer a(src*m*k*batches), b(src*k*n*batches), d(dst*m*n*batches);
    Buffer bias_v(bias ? n*dst : 0), scale_a(fp8 ? sizeof(float) : 0),
           scale_b(fp8 ? sizeof(float) : 0), work(32u<<20);
    a.fill(input, 1);
    b.fill(input, 2);

    Layout la(input,ta?k:m,ta?m:k,batches), lb(input,tb?n:k,tb?k:n,batches);
    Layout ld(output,m,n,batches);
    Operation op;
    // D^T = op(B)^T op(A)^T, with a bias for each logical column of D.
    op.set(HIPBLASLT_MATMUL_DESC_TRANSA, tb ? HIPBLAS_OP_T : HIPBLAS_OP_N);
    op.set(HIPBLASLT_MATMUL_DESC_TRANSB, ta ? HIPBLAS_OP_T : HIPBLAS_OP_N);
    if (fp8) {
        HIP(hipMemcpy(scale_a.ptr, &alpha, sizeof(alpha), hipMemcpyHostToDevice));
        HIP(hipMemcpy(scale_b.ptr, &alpha, sizeof(alpha), hipMemcpyHostToDevice));
        op.set(HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, scale_b.ptr);
        op.set(HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, scale_a.ptr);
    }
    if (bias) {
        bias_v.fill(output, 3);
        op.set(HIPBLASLT_MATMUL_DESC_EPILOGUE, c.epilogue == "bias" ?
               HIPBLASLT_EPILOGUE_BIAS : HIPBLASLT_EPILOGUE_GELU_BIAS);
        op.set(HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, output);
        op.set(HIPBLASLT_MATMUL_DESC_BIAS_POINTER, bias_v.ptr);
    }
    LT(hipblasLtMatmulPreferenceSetAttribute, op.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
       &work.bytes, sizeof(work.bytes));
    hipblasLtMatmulHeuristicResult_t h{};
    int found = 0;
    LT(hipblasLtMatmulAlgoGetHeuristic, handle, op.desc, lb.desc, la.desc,
       ld.desc, ld.desc, op.pref, 1, &h, &found);
    if (!found) throw std::runtime_error("hipBLASLt returned no algorithm");

    const bool warm = bench_vector_add_warmup();
    if (sweep) {
        std::cout << R"({"type":"info",)" << c.json() << ",\"required_workspace\":" << h.workspaceSize;
        a.describe("a"); b.describe("b"); d.describe("d"); bias_v.describe("bias");
        scale_a.describe("scale_a"); scale_b.describe("scale_b"); work.describe("workspace");
        std::cout << "}" << std::endl;
    }
    for (int i=0; i<reps; i++) {
        HIP(hipMemset(d.ptr, 0, d.bytes));
        HIP(hipDeviceSynchronize());
        if (warm) bench_warmer_run();
        if (sweep) lt_begin<<<1,1>>>();
        bench_lap_begin(&timer, nullptr);
        LT(hipblasLtMatmul, handle, op.desc, &alpha, b.ptr, lb.desc, a.ptr, la.desc,
           &beta, d.ptr, ld.desc, d.ptr, ld.desc, &h.algo, work.ptr, work.bytes, nullptr);
        bench_lap_t lap = bench_lap_end(&timer, nullptr);
        if (sweep) {
            lt_end<<<1,1>>>();
            HIP(hipDeviceSynchronize());
        }
        if (bench_cpu_verify()) {
            if (output == HIP_R_32F) verify<float>(c,d,1e-5f);
            else if (output == HIP_R_16F) verify<__half>(c,d,0.002f);
            else verify<hip_bfloat16>(c,d,0.01f);
        }
        std::cout << R"({"type":"kernel","name":"hipblasLtMatmul","iter":)" << i
                  << R"(,"time_ms":)" << lap.gpu_ms << R"(,"host_time_ms":)" << lap.host_ms
                  << R"(,"params":{)" << c.json() << R"(,"vector_add_warmup":)" << (warm?"true":"false")
                  << R"(,"verification":")" << bench_verification_label("sampled") << "\"}}" << std::endl;
        if (!sweep)
            std::cout << R"({"type":"summary","total_time_ms":)" << lap.gpu_ms << "}" << std::endl;
    }
}

int main(int argc, char** argv) try {
    const bool sweep = argc != 1;
    int reps = 1;
    std::vector<Case> plan;
    if (!sweep) plan.push_back(single_case());
    else {
        if (argc!=5 || std::string(argv[1])!="--sweep" || std::string(argv[3])!="--repeats")
            throw std::runtime_error("expected --sweep cases.tsv --repeats 7");
        reps = std::stoi(argv[4]);
        if (reps<1 || std::to_string(reps)!=argv[4]) throw std::runtime_error("invalid repeats");
        std::ifstream in(argv[2]);
        std::string line;
        if (!std::getline(in,line) || line!="size\tshape\tdtype\ttranspose\tepilogue\tbatch_count")
            throw std::runtime_error("missing TSV header");
        while (std::getline(in,line)) plan.push_back(lookup(line));
        if (plan.empty() || !in.eof()) throw std::runtime_error("empty or unreadable sweep");
    }
    hipblasLtHandle_t handle;
    LT(hipblasLtCreate, &handle);
    bench_timer_t timer;
    bench_timer_create(&timer);
    int failed = 0;
    for (const auto& c: plan) {
        try { run(handle,timer,c,reps,sweep); }
        catch (const std::exception& e) {
            std::cout << R"({"type":"error","severity":"fatal","message":")"
                      << e.what() << R"(","params":{)" << c.json() << "}}" << std::endl;
            ++failed;
        }
    }
    bench_timer_destroy(&timer);
    LT(hipblasLtDestroy, handle);
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return EXIT_FAILURE;
}
