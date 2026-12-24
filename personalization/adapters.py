"""Save and reload independent user adapters against a pinned base."""

from hashlib import sha256
from pathlib import Path
import json

from peft import LoraConfig, PeftModel, get_peft_model
import torch

from personalization.model import ModelConfig


def attach(model, config: ModelConfig, settings: dict):
    lora = LoraConfig(
        r=settings["rank"],
        lora_alpha=settings["alpha"],
        target_modules=settings["target_modules"],
        revision=config.revision,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


def frozen_snapshot(model) -> str:
    digest = sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            continue
        digest.update(name.encode("utf-8"))
        digest.update(memoryview(parameter.detach().contiguous().view(torch.uint8).cpu().numpy()))
    return digest.hexdigest()


def open_user_adapter(model, folder: Path, config: ModelConfig, user_id: str, name: str | None = None):
    path = folder / user_id
    metadata = json.loads((path / "training.json").read_text(encoding="utf-8"))
    if metadata["user_id"] != user_id:
        raise ValueError(f"Adapter identity does not match {user_id}.")
    if any(metadata["model"][key] != getattr(config, key) for key in ("model_id", "revision", "dtype")):
        raise ValueError("The adapter was trained against a different base checkpoint or dtype.")
    adapter_name = name or user_id
    if isinstance(model, PeftModel):
        if adapter_name not in model.peft_config:
            model.load_adapter(path, adapter_name=adapter_name, is_trainable=False)
    else:
        model = PeftModel.from_pretrained(model, path, adapter_name=adapter_name, is_trainable=False)
    model.set_adapter(adapter_name)
    model.requires_grad_(False)
    model.eval()
    return model, metadata
