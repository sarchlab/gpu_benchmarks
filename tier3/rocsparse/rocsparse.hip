#include "../../common_hip/bench_timing.h"
#include <rocsparse/rocsparse.h>
#include "cases.h"
#include <fstream>
#include <iostream>

extern "C" __global__ void lt_begin() {}
extern "C" __global__ void lt_end() {}

static void check(rocsparse_status s, const char* call) {
    if (s != rocsparse_status_success)
        throw std::runtime_error(std::string(call) + " failed, status " + std::to_string(int(s)));
}
#define SP(fn, ...) check(fn(__VA_ARGS__), #fn)

template<class T>
struct Buffer {
    T* ptr = nullptr;
    size_t count = 0;
    size_t bytes() const { return count*sizeof(T); }
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) BENCH_TIMING_CHECK(hipFree(ptr)); }
    void allocate(size_t n) {
        count = n;
        if (n) BENCH_TIMING_CHECK(hipMalloc(&ptr, bytes()));
    }
    void upload(const std::vector<T>& data) {
        allocate(data.size());
        if (count) BENCH_TIMING_CHECK(hipMemcpy(ptr,data.data(),bytes(),hipMemcpyHostToDevice));
    }
    void verify(const std::vector<T>& expected, const char* name) const {
        std::vector<T> result(count);
        BENCH_TIMING_CHECK(hipMemcpy(result.data(),ptr,bytes(),hipMemcpyDeviceToHost));
        if (result != expected) throw std::runtime_error(std::string("mismatch in ")+name);
    }
    void describe(const std::string& name) const {
        std::cout << ",\"" << name << "\":\"0x" << std::hex << uintptr_t(ptr)
                  << std::dec << "\",\"" << name << "_bytes\":" << bytes();
    }
};

constexpr auto fp32 = rocsparse_datatype_f32_r;
constexpr auto normal = rocsparse_operation_none;

struct Operand {
    Buffer<int32_t> row, col;
    Buffer<float> val;
    rocsparse_spmat_descr csr{};
    rocsparse_dnmat_descr dense{};
    rocsparse_dnvec_descr vec{};

    Operand(int n, int columns, const Matrix* input) {
        if (input) {
            row.upload(input->row);
            col.upload(input->col);
            val.upload(input->val);
        } else if (columns) {
            val.allocate(n*columns);
        } else {
            row.allocate(n+1);
        }
        if (!columns)
            SP(rocsparse_create_csr_descr, &csr, n,n,val.count,row.ptr,col.ptr,val.ptr,
               rocsparse_indextype_i32,rocsparse_indextype_i32,rocsparse_index_base_zero,fp32);
        else if (columns==1)
            SP(rocsparse_create_dnvec_descr, &vec,n,val.ptr,fp32);
        else
            SP(rocsparse_create_dnmat_descr, &dense,n,columns,columns,val.ptr,fp32,rocsparse_order_row);
    }
    ~Operand() {
        if (csr) rocsparse_destroy_spmat_descr(csr);
        if (vec) rocsparse_destroy_dnvec_descr(vec);
        if (dense) rocsparse_destroy_dnmat_descr(dense);
    }
    void describe(const std::string& prefix) const {
        row.describe(prefix+"_row"); col.describe(prefix+"_col"); val.describe(prefix+"_val");
    }
    void verify_structure(const Matrix& expected) const {
        if (csr) {
            row.verify(expected.row,"CSR row offsets");
            col.verify(expected.col,"CSR column indices");
        }
    }
};

struct Product {
    rocsparse_handle handle;
    Operand a, b, c;
    Buffer<uint8_t> work;
    size_t bytes = 0;
    const float alpha = 1, beta = 0;
    explicit Product(rocsparse_handle h, const Case& spec, const Matrix& left, const Matrix& right)
        : handle(h), a(spec.size,0,&left), b(spec.size,spec.rhs,&right),
          c(spec.size,spec.rhs,nullptr) {
        if (c.csr) {
            spgemm(rocsparse_spgemm_stage_buffer_size);
            allocate_workspace();
            spgemm(rocsparse_spgemm_stage_nnz);
            int64_t rows, cols, nnz;
            SP(rocsparse_spmat_get_size, c.csr,&rows,&cols,&nnz);
            if (rows!=spec.size || cols!=spec.size || nnz<=0 || nnz>16*rows)
                throw std::runtime_error("unexpected sparse product size");
            c.col.allocate(nnz);
            c.val.allocate(nnz);
            SP(rocsparse_csr_set_pointers, c.csr,c.row.ptr,c.col.ptr,c.val.ptr);
            spgemm(rocsparse_spgemm_stage_symbolic);
        } else if (c.vec) {
            spmv(rocsparse_spmv_stage_buffer_size);
            allocate_workspace();
            spmv(rocsparse_spmv_stage_preprocess);
        } else {
            spmm(rocsparse_spmm_stage_buffer_size);
            allocate_workspace();
            spmm(rocsparse_spmm_stage_preprocess);
        }
        BENCH_TIMING_CHECK(hipDeviceSynchronize());
    }
    void allocate_workspace() {
        // Keep a non-null workspace even for algorithms with no temporary data.
        work.allocate(std::max<size_t>(bytes,1));
    }
    void spmv(rocsparse_spmv_stage stage) {
        SP(rocsparse_spmv, handle,normal,&alpha,a.csr,b.vec,&beta,c.vec,
           fp32,rocsparse_spmv_alg_csr_rowsplit,stage,&bytes,work.ptr);
    }
    void spmm(rocsparse_spmm_stage stage) {
        SP(rocsparse_spmm, handle,normal,normal,&alpha,a.csr,b.dense,&beta,c.dense,
           fp32,rocsparse_spmm_alg_csr_row_split,stage,&bytes,work.ptr);
    }
    void spgemm(rocsparse_spgemm_stage stage) {
        // A valid D descriptor is required. A null beta disables the D term.
        SP(rocsparse_spgemm, handle,normal,normal,&alpha,a.csr,b.csr,nullptr,a.csr,c.csr,
           fp32,rocsparse_spgemm_alg_default,stage,&bytes,work.ptr);
    }
    void execute() {
        if (c.csr) spgemm(rocsparse_spgemm_stage_numeric);
        else if (c.vec) spmv(rocsparse_spmv_stage_compute);
        else spmm(rocsparse_spmm_stage_compute);
    }
};

static void run(rocsparse_handle handle, bench_timer_t& timer, const Case& spec, int repeats, bool sweep) {
    const Matrix left = generate(spec,false), right = generate(spec,true);
    const bool verify = bench_cpu_verify(), warm = bench_vector_add_warmup(!sweep);
    const Matrix expected = verify ? reference(spec,left,right) : Matrix{};
    Product product(handle,spec,left,right);
    if (verify) product.c.verify_structure(expected);
    if (sweep) {
        std::cout << R"({"type":"info",)" << spec.json();
        product.a.describe("a"); product.b.describe("b"); product.c.describe("c");
        product.work.describe("workspace");
        std::cout << "}" << std::endl;
    }
    for (int i=0; i<repeats; ++i) {
        BENCH_TIMING_CHECK(hipMemset(product.c.val.ptr,0,product.c.val.bytes()));
        BENCH_TIMING_CHECK(hipDeviceSynchronize());
        if (warm) bench_warmer_run();
        if (sweep) {
            lt_begin<<<1,1>>>();
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
        }
        bench_lap_begin(&timer,nullptr);
        product.execute();
        auto lap = bench_lap_end(&timer,nullptr);
        if (sweep) {
            lt_end<<<1,1>>>();
            BENCH_TIMING_CHECK(hipDeviceSynchronize());
        }
        if (verify) {
            product.c.verify_structure(expected);
            product.c.val.verify(expected.val,"product values");
        }
        std::cout << R"({"type":"kernel","name":")" << spec.api() << R"(","iter":)" << i
                  << R"(,"time_ms":)" << lap.gpu_ms << R"(,"host_time_ms":)" << lap.host_ms
                  << R"(,"params":{)" << spec.json() << R"(,"vector_add_warmup":)" << (warm?"true":"false")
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
        if (!std::getline(in,line) || line != "size\toperation\tpattern\trhs")
            throw std::runtime_error("missing TSV header");
        while (std::getline(in,line)) plan.push_back(lookup(line));
        if (plan.empty() || !in.eof()) throw std::runtime_error("empty or unreadable sweep");
    }
    rocsparse_handle handle;
    SP(rocsparse_create_handle, &handle);
    bench_timer_t timer;
    bench_timer_create(&timer);
    for (const auto& c : plan) run(handle,timer,c,repeats,sweep);
    bench_timer_destroy(&timer);
    SP(rocsparse_destroy_handle, handle);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
