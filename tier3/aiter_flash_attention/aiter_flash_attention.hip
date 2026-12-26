#include "../aiter_common/attention.h"
using namespace attention;

// Batch-mode causal specialization from csrc/cpp_itfs/mha_fwd.cu.
// Keep only the slots in this object's 512-byte ELF kernarg segment.
struct FlashAttention {
    static constexpr auto name = "aiter_flash_attention";
    static constexpr auto scale = "tokens";
    static constexpr auto axis = "kv_heads";
#ifdef GPUBENCH_GFX950
    static constexpr auto symbol = "_ZN5aiter26fmha_fwd_hd128_bf16_causalE";
#else
    static constexpr auto symbol = "_ZN5aiter31fmha_fwd_hd128_bf16_causal_rtneE";
#endif
    static constexpr int block = 512;
    static Shape shape(Case c) { return {c.length, 1, c.extent, false}; }
    static dim3 grid(const Shape& s) { return dim3((s.tokens+511)/512, heads, s.batch); }

    struct Args {
        Arg<void*> out, q, k, v, lse;
        Arg<float> scalar;
        Arg<int32_t> length, q_row, q_tile, q_head, q_batch, gqa,
                     k_row, k_head, k_batch, tune, save_lse, kv_length,
                     q_dim, v_dim, q_heads, v_row, v_head, v_batch,
                     out_row, out_head, out_batch;
        Arg<void*> q_seq, k_seq;
        Arg<int32_t> lse_head;
        Arg<void*> q_padding, k_padding;
    };
    static_assert(sizeof(Args) == 512);

    static Args arguments(const Shape& s, const Tensors& t) {
        Args a{};
        a.out.value = t.out.ptr;
        a.q.value = t.q.ptr;
        a.k.value = t.k.ptr;
        a.v.value = t.v.ptr;
        a.scalar.value = 1.0 / std::sqrt(double(dim));
        a.length.value = a.kv_length.value = s.tokens;
        a.q_row.value = a.out_row.value = heads*dim*2;
        a.q_tile.value = 256*a.q_row.value;
        a.q_head.value = a.out_head.value = a.k_head.value = a.v_head.value = dim*2;
        a.q_batch.value = a.out_batch.value = s.tokens*a.q_row.value;
        a.gqa.value = heads/s.kv_heads;
        a.k_row.value = a.v_row.value = s.kv_heads*dim*2;
        a.k_batch.value = a.v_batch.value = s.tokens*a.k_row.value;
        a.tune.value = 5;
        a.q_dim.value = a.v_dim.value = dim;
        a.q_heads.value = heads;
        return a;
    }
};

int main(int argc, char** argv) {
    return attention::execute<FlashAttention>(argc, argv);
}
