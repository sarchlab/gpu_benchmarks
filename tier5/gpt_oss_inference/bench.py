"""Miniature gpt-oss-20b prefill (MoE decoder: alternating sliding-window and full attention, every
MLP a mixture of experts).

Source: openai/gpt-oss-20b, random weights.
Official: 24 layers, hidden 2880, 64 heads, 8 KV heads, 32 experts (4 per token), expert MLP 2880,
sliding window 128, vocab 201088 (released weights are MXFP4; this runs unquantized).
Kept: sliding/full alternation, expert MLP = hidden. Shrunk: 2 experts per token, window 32.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common_python'))
import llm_prefill as lp  # noqa: E402

from transformers import GptOssConfig, GptOssForCausalLM  # noqa: E402


def benchmark():
    p = lp.common_params(moe=True)
    hidden, heads = p['hidden_size'], p['hidden_size'] // 64
    config = GptOssConfig(
        vocab_size=p['vocab_size'],
        hidden_size=hidden,
        intermediate_size=hidden,
        num_hidden_layers=p['num_hidden_layers'],
        num_attention_heads=heads,
        num_key_value_heads=max(heads // 4, 1),
        head_dim=64,
        num_local_experts=p['num_experts'],
        num_experts_per_tok=2,
        sliding_window=32,
        tie_word_embeddings=False,
    )
    lp.run('gpt_oss_inference', GptOssForCausalLM, config, p)


if __name__ == '__main__':
    benchmark()
