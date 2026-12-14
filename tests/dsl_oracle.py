"""Numerical tests for the optional reference-generation environment."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier4/dsl"))
from oracle import DTYPES, bf16_dk, normalized


class AttentionReferenceTest(unittest.TestCase):
    def test_bf16_gradient_with_a_changing_row_maximum(self):
        # Compare the closed-form reference against an explicit two-block
        # online softmax recurrence, including its discarded low bits.
        def cast(x):
            return x.astype(DTYPES["bf16"]).astype(np.float32)

        rng = np.random.default_rng(192)
        q, k, v, grad = [cast(rng.standard_normal((128, 8)).astype(np.float32))
                         for _ in range(4)]
        scale = np.float32(8 ** -.5)
        logits = (q @ k.T) * scale
        logits[np.triu_indices(len(q), k=1)] = -np.inf
        peak = np.full((128, 1), -np.inf, dtype=np.float32)
        denominator = np.zeros_like(peak)
        acc = np.zeros_like(q)
        for j in (0, 64):
            tile = logits[:, j:j+64]
            updated = np.maximum(peak, tile.max(axis=1, keepdims=True))
            ratio = np.exp(peak - updated)
            weights = np.exp(tile - updated)
            denominator = denominator * ratio + weights.sum(axis=1, keepdims=True)
            acc = acc * ratio + cast(weights) @ v[j:j+64]
            peak = updated
        prob = normalized(logits)
        dp = grad @ v.T
        delta = (grad * (acc / denominator)).sum(axis=1, keepdims=True)
        expected = cast(cast(prob * (dp - delta)).T @ q * scale)
        actual = bf16_dk(logits, prob, dp, q, np.arange(len(q)), np.arange(q.shape[1]), scale)
        np.testing.assert_allclose(actual, expected, rtol=.01, atol=.0001)
        exact = (prob * (dp - (prob * dp).sum(axis=1, keepdims=True))).T @ q * scale
        self.assertGreater(np.max(np.abs(exact - expected)), .001)


if __name__ == "__main__":
    unittest.main()
