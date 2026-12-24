"""Verify context scopes, time cutoffs, and empty-pool behavior."""

import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class ContextTest(unittest.TestCase):
    def test_structured_encoding_filters_future_and_preserves_confidence(self) -> None:
        import torch

        from personalization.context import ContextPool, SCOPES, encode_history

        dataset = json.loads((ROOT / "data/synthetic-v1.json").read_text())
        first, second = dataset["users"][:2]
        first_encoding = encode_history(first["training"], "2025-08-01", width=64, limit=8)
        second_encoding = encode_history(second["training"], "2025-08-01", width=64, limit=8)
        self.assertEqual(first_encoding.records.shape, (len(SCOPES), 8, 66))
        uncertainty = SCOPES.index("uncertainty")
        self.assertEqual(first_encoding.mask[uncertainty].sum().item(), 4)
        self.assertLess(first_encoding.weights[uncertainty, 0].item(), 0.2)
        self.assertFalse(torch.equal(first_encoding.records, second_encoding.records))
        reordered = encode_history(list(reversed(first["training"])), "2025-08-01", width=64, limit=8)
        torch.testing.assert_close(first_encoding.records, reordered.records)
        past = encode_history(first["training"], first["training"][0]["date"], width=64, limit=8)
        self.assertFalse(past.mask.any())
        for mode in ("mean", "attention"):
            pooled = ContextPool(64, mode)
            result = pooled(first_encoding)
            self.assertEqual(result.shape, (len(SCOPES), 66))
            self.assertTrue(torch.isfinite(result).all())
            self.assertTrue(torch.equal(pooled(past), torch.zeros_like(result)))
