"""Load an immutable model revision and build the shared chat prompt."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    revision: str
    license: str
    dtype: str
    seed: int
    max_new_tokens: int

    @classmethod
    def read(cls, path: Path) -> "ModelConfig":
        config = cls(**json.loads(path.read_text(encoding="utf-8")))
        if not re.fullmatch(r"[0-9a-f]{40}", config.revision):
            raise ValueError("The model revision must be a full Hub commit SHA.")
        if config.dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError(f"Unsupported model dtype: {config.dtype}")
        if config.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")
        return config


def load_base(config: ModelConfig, device: torch.device):
    """Load and freeze the model and return it with its tokenizer."""
    torch.manual_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id, revision=config.revision, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        revision=config.revision,
        dtype=getattr(torch, config.dtype),
        device_map={"": str(device)},
        trust_remote_code=False,
        use_safetensors=True,
    )
    model.requires_grad_(False)
    model.eval()
    return model, tokenizer


def chat_input(tokenizer, prompt: str, device: torch.device):
    """Tokenize a single query using the checkpoint's conversation template."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)


def choice_logits(model, tokenizer, device, prompt, choices):
    """Score first option-letter tokens under a fixed JSON response prefix."""
    tokens = chat_input(tokenizer, prompt, device)["input_ids"]
    prefix = tokenizer.encode('{"answer":"', add_special_tokens=False)
    choice_tokens = [tokenizer.encode(label, add_special_tokens=False) for label in choices]
    if any(len(choice) != 1 for choice in choice_tokens):
        raise ValueError("Choice scoring requires single-token option letters.")
    prefix_tensor = torch.tensor([prefix], device=device)
    logits = model(input_ids=torch.cat((tokens, prefix_tensor), dim=1), use_cache=False).logits[0, -1]
    return logits[[choice[0] for choice in choice_tokens]].float()
