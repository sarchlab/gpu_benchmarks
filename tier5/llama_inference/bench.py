"""Miniature Llama 3.1 prefill (dense decoder: grouped-query attention, SwiGLU MLP, RMSNorm).

Source: meta-llama/Llama-3.1-8B, random weights.
Official: 32 layers, hidden 4096, 32 heads, 8 KV heads, MLP 14336 (3.5x), vocab 128256.
Kept: 4 heads per KV head, MLP ratio 3.5, llama3 rope scaling.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import llm_prefill as lp  # noqa: E402

from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402


def benchmark():
    p = lp.common_params(moe=False)
    hidden, heads = p['hidden_size'], p['hidden_size'] // 64
    config = LlamaConfig(
        vocab_size=p['vocab_size'],
        hidden_size=hidden,
        intermediate_size=hidden * 7 // 2,
        num_hidden_layers=p['num_hidden_layers'],
        num_attention_heads=heads,
        num_key_value_heads=max(heads // 4, 1),
        max_position_embeddings=131072,
        rms_norm_eps=1e-5,
        rope_parameters={'rope_type': 'llama3', 'rope_theta': 500000.0, 'factor': 8.0,
                         'low_freq_factor': 1.0, 'high_freq_factor': 4.0,
                         'original_max_position_embeddings': 8192},
        tie_word_embeddings=False,
    )
    lp.run('llama_inference', LlamaForCausalLM, config, p)


if __name__ == '__main__':
    benchmark()
