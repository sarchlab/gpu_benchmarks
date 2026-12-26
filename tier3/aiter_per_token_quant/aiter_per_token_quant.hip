#include "../aiter_common/bench.h"
#include "../aiter_common/routing_quant_ref.h"
#include "quant_kernels.cu"

template<class>
struct Quant {
    int rows, width;
    bool fp8;
    AiterTensor input, output, scales;

    explicit Quant(const bench::Case& c)
        : rows(c.rows), width(c.extent), fp8(c.dtype == "fp8"),
          input(AiterTensor::empty({rows, width}, AITER_DTYPE_bf16, 0)),
          output(AiterTensor::empty({rows, width}, fp8 ? AITER_DTYPE_fp8 : AITER_DTYPE_i8, 0)),
          scales(AiterTensor::empty({rows}, AITER_DTYPE_fp32, 0)) {
        std::vector<hip_bfloat16> data(input.numel());
        for (int r=0; r<rows; ++r)
            for (int j=0; j<width; ++j)
                data[r*width+j] = hip_bfloat16(reference::level(r,j)*reference::unit(r));
        BENCH_TIMING_CHECK(hipMemcpy(input.ptr, data.data(), data.size()*sizeof(hip_bfloat16),
                                    hipMemcpyHostToDevice));
    }

    void clear() {
        // Neither encoding can produce 0x80 for these inputs.
        BENCH_TIMING_CHECK(hipMemset(output.ptr, 0x80, output.numel()));
        BENCH_TIMING_CHECK(hipMemset(scales.ptr, 0, rows*sizeof(float)));
    }

    void launch() { aiter::dynamic_per_token_scaled_quant(output, input, scales); }

    void verify() const {
        const auto data = bench::download(static_cast<uint8_t*>(output.ptr), output.numel());
        const auto factors = bench::download(static_cast<float*>(scales.ptr), rows);
        uint8_t table[35];
        for (int i=0; i<35; ++i) table[i] = reference::quantized(i-17, fp8);
        for (int r=0; r<rows; ++r) {
            const float expected = 17*reference::unit(r)/(fp8 ? reference::fp8_max : 127);
            if (!(std::abs(factors[r]-expected) <= 1e-6f*expected))
                throw std::runtime_error("wrong scale at row " + std::to_string(r) +
                                         ": got " + std::to_string(factors[r]));
            for (int j=0; j<width; ++j) {
                const auto want = table[reference::level(r,j)+17];
                const auto got = data[r*width+j];
                if (got != want)
                    throw std::runtime_error("wrong byte at row " + std::to_string(r) +
                        ", column " + std::to_string(j) + ": got " + std::to_string(got) +
                        ", expected " + std::to_string(want));
            }
        }
    }
};

int main(int argc, char** argv) {
    return bench::execute<Quant>(argc, argv, "aiter_per_token_quant", "width", "1024", "fp8");
}
