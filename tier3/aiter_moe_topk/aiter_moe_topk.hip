#include "../aiter_common/bench.h"
#include "../aiter_common/routing_quant_ref.h"
#define AITER_NO_TORCH_TYPES
#include "topk_gating_kernels.cuh"

// Instantiate just the upstream specialization used here.
namespace aiter {
template void topk_gating_launch<hip_bfloat16, float, SCORE_SOFTMAX>(const topk_gating_params&);
}

template<class>
struct Router {
    int rows, experts;
    bench::Buffer<hip_bfloat16> input;
    bench::Buffer<float> weights;
    bench::Buffer<int> ids;

    explicit Router(const bench::Case& c)
        : rows(c.rows), experts(c.extent), input(rows*experts), weights(rows*2), ids(rows*2) {
        input.fill([&](int i) { return reference::logit(i/experts, i%experts, experts); });
    }

    void clear() {
        BENCH_TIMING_CHECK(hipMemset(weights.ptr, 0, weights.count*sizeof(float)));
        BENCH_TIMING_CHECK(hipMemset(ids.ptr, 0xff, ids.count*sizeof(int)));
    }

    void launch() {
        const aiter::topk_gating_params p{
            .gating=input.ptr, .bias=nullptr, .weights=weights.ptr, .ids=ids.ptr,
            .stride_tk=2, .num_experts=experts, .gating_stride=experts,
            .num_shared_experts=0, .topk=2, .num_tokens=rows, .num_valid_rows=nullptr,
            .routed_scaling_factor=1.0f, .need_renorm=true, .stream=nullptr,
        };
        aiter::topk_gating_launch<hip_bfloat16, float, aiter::SCORE_SOFTMAX>(p);
    }

    void verify() const {
        const auto probabilities = bench::download(weights.ptr, weights.count);
        const auto indices = bench::download(ids.ptr, ids.count);
        for (int r=0; r<rows; ++r) {
            const auto expected = reference::route(r, experts);
            for (int k=0; k<2; ++k) {
                if (indices[r*2+k] != expected.ids[k] ||
                    !(std::abs(probabilities[r*2+k]-expected.weights[k]) <= 1e-5))
                    throw std::runtime_error("wrong expert or weight at row " + std::to_string(r) +
                        ", rank " + std::to_string(k) + ": got " + std::to_string(indices[r*2+k]) +
                        ", " + std::to_string(probabilities[r*2+k]));
            }
        }
    }
};

int main(int argc, char** argv) {
    return bench::execute<Router>(argc, argv, "aiter_moe_topk", "experts", "8", "bf16");
}
