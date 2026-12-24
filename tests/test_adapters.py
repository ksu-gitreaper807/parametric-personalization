"""Verify independent loading, identity checks, and switching on a tiny model."""

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(package) for package in ("torch", "peft", "transformers")),
                     "requires the model runtime")
class AdapterTest(unittest.TestCase):
    def test_save_reload_and_switch_preserve_frozen_model(self) -> None:
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from personalization.adapters import attach, frozen_snapshot, open_user_adapter
        from personalization.model import ModelConfig

        config = ModelConfig("synthetic-tiny-qwen", "0" * 40, "synthetic", "float32", 0, 4)
        settings = {"rank": 4, "alpha": 8, "target_modules": ["q_proj", "v_proj"]}
        architecture = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                   num_attention_heads=4, num_key_value_heads=2)
        torch.manual_seed(0)
        base = Qwen2ForCausalLM(architecture).eval()
        state = {name: tensor.clone() for name, tensor in base.state_dict().items()}
        tokens = torch.tensor([[1, 2, 3]])
        with torch.inference_mode():
            baseline = base(tokens).logits
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            outputs = {}
            for user_id, scale in (("user-01", 0.2), ("user-02", -0.3)):
                source = Qwen2ForCausalLM(architecture)
                source.load_state_dict(state)
                model = attach(source, config, settings).eval()
                before = frozen_snapshot(model)
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        if ".lora_B." in name:
                            parameter.copy_(torch.randn_like(parameter) * scale)
                    outputs[user_id] = model(tokens).logits
                self.assertEqual(before, frozen_snapshot(model))
                path = root / user_id
                model.save_pretrained(path)
                (path / "training.json").write_text(json.dumps({"user_id": user_id, "model": asdict(config)}))
            self.assertFalse(torch.allclose(outputs["user-01"], outputs["user-02"]))
            model, _ = open_user_adapter(base, root, config, "user-01")
            torch.testing.assert_close(model(tokens).logits, outputs["user-01"])
            model, _ = open_user_adapter(model, root, config, "user-02")
            torch.testing.assert_close(model(tokens).logits, outputs["user-02"])
            with model.disable_adapter():
                torch.testing.assert_close(model(tokens).logits, baseline)
            model, _ = open_user_adapter(model, root, config, "user-01")
            torch.testing.assert_close(model(tokens).logits, outputs["user-01"])
            wrong_revision = ModelConfig(config.model_id, "1" * 40, config.license, config.dtype, 0, 4)
            with self.assertRaisesRegex(ValueError, "different base"):
                open_user_adapter(model, root, wrong_revision, "user-01")
