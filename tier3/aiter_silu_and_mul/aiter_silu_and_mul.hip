#include "../aiter_common/bench.h"
#include "activation_kernels.cu"

template<class T>
struct SiluAndMul {
    int columns;
    AiterTensor input_tensor, output_tensor;
    struct Output {
        T* ptr;
        size_t count;
    } output;

    explicit SiluAndMul(const bench::Case& c)
        : columns(c.extent),
          input_tensor(AiterTensor::empty({c.rows, 2*columns}, dtype(c), 0)),
          output_tensor(AiterTensor::empty({c.rows, columns}, dtype(c), 0)),
          output{static_cast<T*>(output_tensor.ptr), output_tensor.numel()} {
        std::vector<T> data(input_tensor.numel());
        for (size_t i = 0; i < data.size(); ++i) data[i] = T(bench::value(i));
        BENCH_TIMING_CHECK(hipMemcpy(input_tensor.ptr, data.data(), data.size()*sizeof(T),
                                    hipMemcpyHostToDevice));
    }

    static AiterDtype dtype(const bench::Case& c) {
        return c.dtype == "fp16" ? AITER_DTYPE_fp16 : AITER_DTYPE_bf16;
    }

    void launch() { aiter::silu_and_mul(output_tensor, input_tensor, 0.0f); }

    float reference(int r, int j) const {
        const int base = r*2*columns + j;
        const float gate = bench::value(base);
        return gate / (1+std::exp(-gate)) * bench::value(base+columns);
    }
};

int main(int argc, char** argv) {
    return bench::execute<SiluAndMul>(argc, argv, "aiter_silu_and_mul", "width", "4096");
}
