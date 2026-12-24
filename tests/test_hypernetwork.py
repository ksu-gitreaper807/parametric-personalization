"""Verify effective-delta imitation and differentiable, reversible injection."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(package) for package in ("torch", "safetensors")),
                     "requires the model runtime")
class HypernetworkTest(unittest.TestCase):
    def test_equivalent_factorizations_have_zero_loss(self) -> None:
        import torch
        from personalization.hypernetwork import effective_delta_loss

        torch.manual_seed(4)
        down = torch.randn(2, 8)
        up = torch.randn(7, 2)
        transform = torch.diag(torch.tensor([0.5, 2.0]))
        equivalent = {"layer": (transform @ down, up @ torch.linalg.inv(transform))}
        target = {"layer": (down, up)}
        self.assertAlmostEqual(effective_delta_loss(equivalent, target).item(), 0.0, places=6)
        self.assertAlmostEqual(effective_delta_loss({"layer": (down, torch.zeros_like(up))}, target).item(), 1.0)

    def test_generated_factors_modulate_output_and_have_gradients(self) -> None:
        import torch
        from torch import nn
        from personalization.context import encode_history
        from personalization.hypernetwork import (
            AdapterGenerator, load_generated, projection_layout, save_generated, use_generated_adapter,
        )

        base = nn.Sequential(nn.Linear(4, 5, bias=False))
        base.requires_grad_(False)
        layout = projection_layout(base, ["0"])
        settings = {"width": 16, "pool": "attention", "latent": 8, "rank": 2, "alpha": 4, "bases": 2}
        generator = AdapterGenerator(layout, settings)
        history = [{
            "id": "first", "date": "2025-01-01", "scope": "stable", "status": "active",
            "source": "observed", "topic": "style", "text": "Inspect the mechanism", "confidence": 0.95,
        }]
        features = encode_history(history, "2025-02-01", 16, 3)
        inputs = torch.ones(1, 4)
        baseline = base(inputs)
        factors = generator(features)
        with use_generated_adapter(base, factors, generator.scale):
            adapted = base(inputs)
        self.assertFalse(torch.allclose(adapted, baseline))
        adapted.sum().backward()
        self.assertIsNotNone(generator.controller[-1].weight.grad)
        self.assertIsNone(base[0].weight.grad)
        torch.testing.assert_close(base(inputs), baseline)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "generated.safetensors"
            save_generated(path, factors)
            loaded = load_generated(path, layout, settings["rank"], torch.device("cpu"))
            with use_generated_adapter(base, loaded, generator.scale):
                torch.testing.assert_close(base(inputs), adapted)
