// Build-only MI300X selector. The ROCprofiler SDK reports the module launch
// performed by this process's own hipblasLtMatmul. Measure separately with
// generate.hip, without API tracing, allocation or library heuristics.
#include "../../common_hip/cdna_arch.h"
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <rocprofiler-sdk/rocprofiler.h>
#include <rocprofiler-sdk/hip/api_id.h>
#include <rocprofiler-sdk/registration.h>

#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(expr) do { auto status = (expr); if (int(status) != 0) \
    throw std::runtime_error(std::string(#expr) + " returned " + std::to_string(int(status))); \
} while (0)

struct Dispatch {
    hipFunction_t fn{};
    dim3 grid, block;
    size_t lds{};
    std::vector<unsigned char> args;
    int count = 0;
    size_t packed_bytes = 0;
};

static thread_local Dispatch *active = nullptr;

static void observe(rocprofiler_callback_tracing_record_t record,
                    rocprofiler_user_data_t *, void *) {
    if (!active || record.phase != ROCPROFILER_CALLBACK_PHASE_ENTER) return;
    const auto &args = static_cast<rocprofiler_callback_tracing_hip_api_data_t *>(record.payload)->args;
    auto &d = *active;
    ++d.count;
    void **extra;
    if (record.operation == ROCPROFILER_HIP_RUNTIME_API_ID_hipExtModuleLaunchKernel) {
        const auto &p = args.hipExtModuleLaunchKernel;
        d.fn = p.func;
        d.grid = dim3(p.globalWorkSizeX, p.globalWorkSizeY, p.globalWorkSizeZ);
        d.block = dim3(p.localWorkSizeX, p.localWorkSizeY, p.localWorkSizeZ);
        d.lds = p.sharedMemBytes;
        extra = p.extra;
    } else {
        const auto &p = args.hipModuleLaunchKernel;
        d.fn = p.func;
        d.grid = dim3(p.gridDimX*p.blockDimX, p.gridDimY*p.blockDimY, p.gridDimZ*p.blockDimZ);
        d.block = dim3(p.blockDimX, p.blockDimY, p.blockDimZ);
        d.lds = p.sharedMemBytes;
        extra = p.extra;
    }
    if (!extra || extra[0] != HIP_LAUNCH_PARAM_BUFFER_POINTER ||
        extra[2] != HIP_LAUNCH_PARAM_BUFFER_SIZE || extra[4] != HIP_LAUNCH_PARAM_END)
        return;
    const auto size = *static_cast<size_t *>(extra[3]);
    d.packed_bytes = size;
    if (size != 136 && size != 156 && size != 172 && size != 192) return;
    auto bytes = static_cast<const unsigned char *>(extra[1]);
    d.args.assign(bytes, bytes+size);
}

static int initialize(rocprofiler_client_finalize_t, void *) {
    rocprofiler_context_id_t context{};
    const rocprofiler_tracing_operation_t operations[] = {
        ROCPROFILER_HIP_RUNTIME_API_ID_hipExtModuleLaunchKernel,
        ROCPROFILER_HIP_RUNTIME_API_ID_hipModuleLaunchKernel,
    };
    if (rocprofiler_create_context(&context) != ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_configure_callback_tracing_service(context,
            ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API, operations, 2, observe, nullptr)
                != ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_start_context(context) != ROCPROFILER_STATUS_SUCCESS) return -1;
    return 0;
}

extern "C" rocprofiler_tool_configure_result_t *rocprofiler_configure(
        uint32_t, const char *, uint32_t, rocprofiler_client_id_t *id) {
    id->name = "Tier 5 hipBLASLt shape selector";
    static rocprofiler_tool_configure_result_t config{sizeof(rocprofiler_tool_configure_result_t),
                                                      initialize, nullptr, nullptr};
    return &config;
}

struct Matrix {
    void *ptr{};
    hipblasLtMatrixLayout_t layout{};
    Matrix(hipDataType type, unsigned rows, unsigned cols) {
        CHECK(hipblasLtMatrixLayoutCreate(&layout, type, cols, rows, cols));
        auto bytes = size_t(rows)*cols*2 + 4096;
        CHECK(hipMalloc(&ptr, bytes));
        CHECK(hipMemset(ptr, 0, bytes));
    }
    ~Matrix() {
        hipblasLtMatrixLayoutDestroy(layout);
        (void)hipFree(ptr);
    }
};

// The supported gfx942 Tensile NT layout has a fixed common prefix and
// either a regular or a split-K suffix. Verify every pointer before clearing
// it. No diagnostic virtual addresses go into the portable solutions.
static size_t relocate(Dispatch &d, void *x, void *w, void *out) {
    auto clear = [&](int off) {
        void *value;
        std::memcpy(&value, d.args.data()+off, sizeof(value));
        std::memset(d.args.data()+off, 0, sizeof(value));
        return value;
    };
    if (clear(32) != w || clear(40) != x || clear(72) != out || clear(80) != out)
        throw std::runtime_error("unexpected Lt matrix slots");
    size_t bytes = 0;
    if (d.args.size() == 156 || d.args.size() == 192) {
        // Tensile inserts 36 bytes of epilogue arguments in the bias-capable
        // split-K specialization. Neither variant needs a workspace here.
        const int split = d.args.size() == 156 ? 104 : 140;
        if (clear(split) != out) throw std::runtime_error("unknown split-K workspace");
        auto sync = clear(split+8);
        hipDeviceptr_t base{};
        CHECK(hipMemGetAddressRange(&base, &bytes, sync));
        if (base != sync || !bytes) throw std::runtime_error("unexpected synchronizer");
    }
    for (size_t i = 104; i < d.args.size(); ++i)
        if (d.args[i]) throw std::runtime_error("unrecognized Lt suffix");
    return bytes;
}

static void select_shape(hipblasLtHandle_t handle, const std::string &dt, int m, int n, int k) {
    if ((dt != "fp16" && dt != "bf16") || m < 1 || n < 1 || k < 1)
        throw std::runtime_error("invalid projection");
    hipDataType type = dt == "fp16" ? HIP_R_16F : HIP_R_16BF;
    Matrix x(type, m, k), w(type, n, k), out(type, m, n);
    hipblasLtMatmulDesc_t desc{};
    hipblasLtMatmulPreference_t pref{};
    CHECK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    CHECK(hipblasLtMatmulPreferenceCreate(&pref));
    hipblasOperation_t transpose = HIPBLAS_OP_T;
    CHECK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                          &transpose, sizeof(transpose)));
    size_t workspace = 0;
    CHECK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &workspace, sizeof(workspace)));
    hipblasLtMatmulHeuristicResult_t algo{};
    int found = 0;
    CHECK(hipblasLtMatmulAlgoGetHeuristic(handle, desc, w.layout, x.layout, out.layout, out.layout,
                                          pref, 1, &algo, &found));
    if (!found || algo.workspaceSize) throw std::runtime_error("no workspace-free Lt solution");
    Dispatch d;
    float alpha = 1, beta = 0;
    active = &d;
    const auto result = hipblasLtMatmul(handle, desc, &alpha, w.ptr, w.layout, x.ptr, x.layout,
                                        &beta, out.ptr, out.layout, out.ptr, out.layout,
                                        &algo.algo, nullptr, 0, nullptr);
    active = nullptr;
    CHECK(result);
    CHECK(hipDeviceSynchronize());
    CHECK(hipblasLtMatmulDescDestroy(desc));
    CHECK(hipblasLtMatmulPreferenceDestroy(pref));
    std::cerr << " launches=" << d.count << " packed=" << d.packed_bytes;
    const char *name = d.fn ? hipKernelNameRef(d.fn) : nullptr;
    if (name) std::cerr << " kernel=" << std::string(name).substr(0, 96);
    std::cerr << std::endl;
    if (d.count != 1 || d.args.empty())
        throw std::runtime_error("expected one supported module launch, observed " + std::to_string(d.count)
                                 + " with " + std::to_string(d.packed_bytes) + " packed bytes");
    auto bytes = relocate(d, x.ptr, w.ptr, out.ptr);
    if (!name || !name[0]) throw std::runtime_error("unnamed Lt kernel");
    std::cout << dt << ' ' << m << ' ' << n << ' ' << k << '\t' << name
              << '\t' << d.grid.x << ',' << d.grid.y << ',' << d.grid.z
              << '\t' << d.block.x << ',' << d.block.y << ',' << d.block.z
              << '\t' << d.lds << '\t' << bytes << '\t';
    for (auto v : d.args) std::cout << std::hex << std::setw(2) << std::setfill('0') << int(v);
    std::cout << std::dec << std::endl;
}

int main() try {
    int initialized = 0;
    CHECK(rocprofiler_is_initialized(&initialized));
    if (!initialized) CHECK(rocprofiler_force_configure(rocprofiler_configure));
    hipDeviceProp_t gpu{};
    CHECK(hipGetDeviceProperties(&gpu, 0));
    if (!bench_cdna_arch(gpu.gcnArchName)) throw std::runtime_error("requires gfx942 or gfx950");
    hipblasLtHandle_t handle{};
    CHECK(hipblasLtCreate(&handle));
    std::string dt;
    int m, n, k;
    int failures = 0;
    while (std::cin >> dt >> m >> n >> k) {
        std::cerr << dt << " " << m << " " << n << " " << k << std::flush;
        try {
            select_shape(handle, dt, m, n, k);
        } catch (const std::exception &e) {
            // Report every unsupported layout in one diagnostic run. A partial
            // selection is an error and the catalog builder also checks coverage.
            std::cerr << "\nFAILED " << dt << " " << m << " " << n << " " << k
                      << " " << e.what() << std::endl;
            ++failures;
        }
    }
    CHECK(hipblasLtDestroy(handle));
    return failures || !std::cin.eof() || !std::cout ? 1 : 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
