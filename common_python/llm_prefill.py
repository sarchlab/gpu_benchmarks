"""
llm_prefill.py  (Python / PyTorch / HuggingFace transformers)

Shared driver of the tier5 LLM benchmarks: one prefill (the forward pass over
the whole prompt that fills the KV cache and returns the logits of the last
position) of a miniature of a published model.

  - The model code is the official transformers implementation. Each bench.py
    gives the released config.json shrunk to a few layers, a small hidden size
    and a small vocabulary; structure (attention type, MoE, normalization) is
    kept. Weights are random: nothing is downloaded.
  - Weights and the prompt are created on the CPU from a fixed seed and then
    copied, so the timed forward is the only thing that launches kernels and
    an instruction trace holds nothing else. Verification is on the CPU too.
  - Timing follows bench_timing.py: the forward runs EXACTLY ONCE per process,
    reported as the single record "forward" (all its kernels together).

Needs transformers >= 5.27 (see README.md of the benchmarks).
"""

import os
import sys

os.environ.setdefault('HF_HUB_OFFLINE', '1')     # nothing may be fetched at run time

import torch  # noqa: E402

import bench_timing as bt  # noqa: E402

KERNEL = 'forward'
DTYPES = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}
SEED = 42


def common_params(moe):
    """The parameters every LLM benchmark takes, in params.json order."""
    p = {
        'seq_len': bt.env_param('seq_len', 32, int),
        'num_hidden_layers': bt.env_param('num_hidden_layers', 2, int),
        'hidden_size': bt.env_param('hidden_size', 256, int),
        'vocab_size': bt.env_param('vocab_size', 1024, int),
    }
    if moe:
        p['num_experts'] = bt.env_param('num_experts', 8, int)
    p['dtype'] = bt.env_param('dtype', 'bfloat16')
    if p['dtype'] not in DTYPES:
        sys.exit('dtype must be one of %s' % ', '.join(DTYPES))
    if p['hidden_size'] % 64:
        sys.exit('hidden_size must be a multiple of 64 (one attention head per 64)')
    return p


def run(name, model_cls, config, params):
    """Build the model, time one prefill of params['seq_len'] tokens, verify, report."""
    print('Running %s with %s' % (name, ', '.join('%s=%s' % kv for kv in params.items())),
          file=sys.stderr)
    torch.manual_seed(SEED)
    model = model_cls(config).to(dtype=DTYPES[params['dtype']]).eval()
    if 'num_experts' in params:
        # The default ("auto") switches between two algorithms depending on the number of
        # tokens; keep the one it uses for long prompts for every seq_len.
        model.set_experts_implementation('grouped_mm')
    ids = torch.randint(0, params['vocab_size'], (1, params['seq_len']))
    print('  %s: %.2f M parameters' % (model_cls.__name__,
                                       sum(p.numel() for p in model.parameters()) / 1e6),
          file=sys.stderr)

    def prefill(x):
        return model(input_ids=x, use_cache=True, logits_to_keep=1).logits

    with torch.no_grad():
        ref = prefill(ids).float()
        model.to('cuda')
        ids = ids.to('cuda')
        out = []
        rec = bt.Recorder(params)
        rec.run(KERNEL, lambda: out.append(prefill(ids)))
        got = out[0].cpu().float()       # copy first, convert on the CPU

    if got.shape != ref.shape or not torch.isfinite(got).all():
        sys.exit('verification MISMATCH: logits of shape %s, finite: %s'
                 % (tuple(got.shape), bool(torch.isfinite(got).all())))
    # Low-precision rounding can send a token to another expert, so the match with the
    # CPU is reported but only a clear disagreement is an error.
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    print('  cosine similarity with the CPU logits: %.5f' % cos, file=sys.stderr)
    if cos < 0.8:
        sys.exit('verification MISMATCH: cosine similarity with the CPU logits %.3f' % cos)
    rec.emit()
