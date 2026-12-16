"""Miniature DeepSeek-V4-Flash prefill (MoE decoder: compressed sparse attention and heavily
compressed attention, manifold-constrained hyper-connections).

Source: deepseek-ai/DeepSeek-V4-Flash, random weights.
Official: 43 layers, hidden 4096, 64 heads of 512, 256 experts (6 per token) + 1 shared, expert MLP
2048, compression 4 (sparse) and 128 (heavy), index top-k 512, window 128, vocab 129280.
Kept: the two attention types alternate, 4 residual streams with 20 Sinkhorn iterations, shared
expert. Shrunk: 2 experts per token, heavy compression 8, index top-k 4, window 32. The hash-routed
bootstrap layers and the MTP layer are left out.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import llm_prefill as lp  # noqa: E402

from transformers import DeepseekV4Config, DeepseekV4ForCausalLM  # noqa: E402


def benchmark():
    p = lp.common_params(moe=True)
    hidden, heads = p['hidden_size'], p['hidden_size'] // 64
    layers = p['num_hidden_layers']
    config = DeepseekV4Config(
        vocab_size=p['vocab_size'],
        hidden_size=hidden,
        moe_intermediate_size=hidden // 2,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=1,
        head_dim=64,
        q_lora_rank=hidden // 4,
        n_routed_experts=p['num_experts'],
        n_shared_experts=1,
        num_experts_per_tok=2,
        layer_types=['heavily_compressed_attention' if i % 2 else 'compressed_sparse_attention'
                     for i in range(layers)],
        mlp_layer_types=['moe'] * layers,
        compress_rates={'compressed_sparse_attention': 4, 'heavily_compressed_attention': 8},
        partial_rotary_factor=0.5,
        sliding_window=32,
        o_groups=2,
        o_lora_rank=hidden // 4,
        index_n_heads=heads,
        index_head_dim=32,
        index_topk=4,
        tie_word_embeddings=False,
    )
    lp.run('deepseek_inference', DeepseekV4ForCausalLM, config, p)


if __name__ == '__main__':
    benchmark()
