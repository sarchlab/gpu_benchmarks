"""Miniature GLM-5.3 prefill (MoE decoder: multi-head latent attention with DeepSeek sparse
attention).

Source: zai-org/GLM-5.3, random weights.
Official: 78 layers (3 dense, then MoE), hidden 6144, 64 heads, 256 experts (8 per token) + 1 shared,
expert MLP 2048, index top-k 2048, vocab 154880.
Kept: latent attention, one dense layer followed by MoE layers, shared expert, an indexer on every
layer. Shrunk: 2 experts per token, latent ranks, index top-k 16. The MTP layer is left out.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import llm_prefill as lp  # noqa: E402

from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM  # noqa: E402


def benchmark():
    p = lp.common_params(moe=True)
    hidden, heads = p['hidden_size'], p['hidden_size'] // 64
    config = GlmMoeDsaConfig(
        vocab_size=p['vocab_size'],
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        moe_intermediate_size=hidden // 2,
        num_hidden_layers=p['num_hidden_layers'],
        first_k_dense_replace=1,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        q_lora_rank=hidden // 4,
        kv_lora_rank=hidden // 8,
        qk_rope_head_dim=32,
        qk_nope_head_dim=32,
        v_head_dim=64,
        n_routed_experts=p['num_experts'],
        n_shared_experts=1,
        num_experts_per_tok=2,
        index_topk=16,
        index_head_dim=32,
        index_n_heads=heads,
        indexer_types=['full'] * p['num_hidden_layers'],
        max_position_embeddings=1048576,
        rope_parameters={'rope_type': 'default', 'rope_theta': 8000000},
        tie_word_embeddings=False,
    )
    lp.run('glm_inference', GlmMoeDsaForCausalLM, config, p)


if __name__ == '__main__':
    benchmark()
