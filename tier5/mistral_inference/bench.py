"""Miniature Ministral 3 prefill (dense decoder: grouped-query attention, SwiGLU MLP, yarn rope,
tied embeddings).

Source: mistralai/Ministral-3-3B-Instruct-2512 (text model), random weights.
Official: 26 layers, hidden 3072, 32 heads, 8 KV heads, MLP 9216 (3x), vocab 131072.
Kept: 4 heads per KV head, MLP ratio 3, yarn rope scaling, tied embeddings.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import llm_prefill as lp  # noqa: E402

from transformers import Ministral3Config, Ministral3ForCausalLM  # noqa: E402


def benchmark():
    p = lp.common_params(moe=False)
    hidden, heads = p['hidden_size'], p['hidden_size'] // 64
    config = Ministral3Config(
        vocab_size=p['vocab_size'],
        hidden_size=hidden,
        intermediate_size=hidden * 3,
        num_hidden_layers=p['num_hidden_layers'],
        num_attention_heads=heads,
        num_key_value_heads=max(heads // 4, 1),
        head_dim=64,
        max_position_embeddings=262144,
        rms_norm_eps=1e-5,
        sliding_window=None,
        rope_parameters={'rope_type': 'yarn', 'rope_theta': 1000000.0, 'factor': 16.0,
                         'beta_fast': 32.0, 'beta_slow': 1.0, 'mscale': 1.0, 'mscale_all_dim': 1.0,
                         'llama_4_scaling_beta': 0.1, 'original_max_position_embeddings': 16384},
        tie_word_embeddings=True,
    )
    lp.run('mistral_inference', Ministral3ForCausalLM, config, p)


if __name__ == '__main__':
    benchmark()
