#include "../aiter_common/attention.h"
using namespace attention;

// AITER csrc/py_itfs_cu/asm_pa.cu, pa_fwd with one query per sequence,
// GQA8, no quantization, a single KV head and 16 tokens per page.
struct PagedAttention {
    static constexpr auto name = "aiter_paged_attention";
    static constexpr auto scale = "context";
    static constexpr auto axis = "batch";
    static constexpr auto symbol = "_ZN5aiter27pa_bf16_noquant_gqa8_1tg_4wE";
    static constexpr int block = 256;
    static Shape shape(Case c) { return {c.length, c.extent, 1, true}; }
    static dim3 grid(const Shape& s) { return dim3(s.kv_heads, s.batch, 1); }

    struct Args {
        Arg<void*> out, q, k, v, table, lengths, k_scale, v_scale;
        Arg<float> scalar;
        Arg<int32_t> table_stride, kv_heads, q_stride, block_stride, kv_stride, mtp, gqa;
        Arg<void*> query_offsets;
    };
    static_assert(sizeof(Args) == 272);

    static Args arguments(const Shape& s, const Tensors& t) {
        Args a{};
        a.out.value = t.out.ptr;
        a.q.value = t.q.ptr;
        a.k.value = t.k.ptr;
        a.v.value = t.v.ptr;
        a.table.value = t.table.ptr;
        a.lengths.value = t.lengths.ptr;
        a.scalar.value = std::log2(std::exp(1.0f)) / std::sqrt(float(dim));
        a.table_stride.value = s.pages();
        a.kv_heads.value = s.kv_heads;
        a.q_stride.value = heads*dim*2;
        a.block_stride.value = a.kv_stride.value = page*dim*2;
        a.gqa.value = heads/s.kv_heads;
        return a;
    }
};

int main(int argc, char** argv) {
    return attention::execute<PagedAttention>(argc, argv);
}
