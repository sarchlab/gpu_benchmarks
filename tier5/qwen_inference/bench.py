"""Miniature Qwen4-35B-A3B prefill (hybrid MoE decoder: gated linear attention layers plus sparse
full-attention layers, hyper-connections, per-layer n-gram embedding).

Source: Qwen/Qwen4-35B-A3B (text model), random weights.
Official: 40 layers (3 linear attention : 1 full attention), hidden 2048, 256 experts (8 per token),
expert MLP 512, 4 residual streams, vocab 248320.
Kept: both attention types (every second layer is full attention here, so 2 layers cover both),
hyper-connections, n-gram embedding on the first layer. Shrunk: 2 experts per token, head sizes,
indexer budget, n-gram tables. The vision tower and the MTP layer are left out.
Without the optional `fla` package transformers uses its PyTorch linear attention, which pads the
prompt to a multiple of 64 tokens: seq_len 8 to 64 cost nearly the same there. Do not install `fla`
halfway through a measurement, it switches to other kernels.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import llm_prefill as lp  # noqa: E402

from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig  # noqa: E402


def benchmark():
    p = lp.common_params(moe=True)
    hidden, heads = p['hidden_size'], p['hidden_size'] // 64
    layers = p['num_hidden_layers']
    config = Qwen4MoeTextConfig(
        vocab_size=p['vocab_size'],
        hidden_size=hidden,
        num_hidden_layers=layers,
        layer_types=['full_attention' if i % 2 else 'linear_attention' for i in range(layers)],
        num_attention_heads=heads,
        num_key_value_heads=max(heads // 4, 1),
        head_dim=64,
        linear_num_key_heads=heads,
        linear_num_value_heads=heads,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        moe_intermediate_size=hidden // 4,
        shared_expert_intermediate_size=hidden // 4,
        num_experts=p['num_experts'],
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=hidden // 8,
        ple_layer_ids=[1],
        ngram_vocab_size_base=p['vocab_size'],
        split_ngram_parts=1,
        indexer_n_heads=1,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=16,
        indexer_compress_ratio=4,
        output_gate_type='sigmoid',
        max_position_embeddings=1048576,
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000000,
                         'partial_rotary_factor': 0.25, 'mrope_interleaved': True,
                         'mrope_section': [3, 3, 2]},
        num_mtp_layers=0,
        bos_token_id=0,
        eos_token_id=0,
        tie_word_embeddings=False,
    )
    lp.run('qwen_inference', Qwen4MoeForCausalLM, config, p)


if __name__ == '__main__':
    benchmark()
