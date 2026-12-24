"""Generate layer-specific LoRA factors without per-user optimization."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import json

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional

from personalization.context import ContextPool, EncodedHistory, SCOPES


@dataclass(frozen=True)
class Projection:
    name: str
    inputs: int
    outputs: int


def projection_layout(model: nn.Module, targets: list[str]) -> list[Projection]:
    layout = [
        Projection(name, module.in_features, module.out_features)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets
    ]
    if {spec.name.rsplit(".", 1)[-1] for spec in layout} != set(targets):
        raise ValueError("One or more requested LoRA target projections are missing.")
    return layout


class AdapterGenerator(nn.Module):
    """Mix small banks of layer-specific factors using a pooled user context."""

    def __init__(self, layout: list[Projection], settings: dict) -> None:
        super().__init__()
        self.layout = layout
        self.rank, self.bases = settings["rank"], settings["bases"]
        self.scale = settings["alpha"] / self.rank
        width, latent = settings["width"], settings["latent"]
        self.pool = ContextPool(width, settings["pool"])
        self.controller = nn.Sequential(
            nn.Flatten(start_dim=0),
            nn.Linear(len(SCOPES) * (width + 2), latent),
            nn.Tanh(),
            nn.Linear(latent, len(layout) * 2 * self.bases),
        )
        self.down_bank = nn.ParameterList(
            nn.Parameter(torch.randn(self.bases, self.rank, spec.inputs) / spec.inputs**0.5) for spec in layout
        )
        self.up_bank = nn.ParameterList(
            nn.Parameter(torch.randn(self.bases, spec.outputs, self.rank) * 0.01) for spec in layout
        )

    def forward(self, context: EncodedHistory) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return self.factors_from_summary(self.pool(context))

    def factors_from_summary(self, summary: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        weights = self.controller(summary).tanh().reshape(len(self.layout), 2, self.bases)
        return {
            spec.name: (
                torch.einsum("b,bri->ri", weight[0], down),
                torch.einsum("b,bor->or", weight[1], up),
            )
            for spec, weight, down, up in zip(self.layout, weights, self.down_bank, self.up_bank, strict=True)
        }


def load_factors(folder: Path, layout: list[Projection], rank: int, scale: float, device: torch.device):
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    if config["r"] != rank or config["lora_alpha"] / rank != scale:
        raise ValueError("Imitation targets must use the configured rank and scale.")
    weights = load_file(folder / "adapter_model.safetensors", device=str(device))
    pairs = {}
    for spec in layout:
        prefix = f"base_model.model.{spec.name}"
        down, up = (weights[f"{prefix}.lora_{factor}.weight"].float() for factor in ("A", "B"))
        if down.shape != (rank, spec.inputs) or up.shape != (spec.outputs, rank):
            raise ValueError(f"Adapter shape mismatch for {spec.name}.")
        pairs[spec.name] = down, up
    return pairs


def effective_delta_loss(generated: dict, target: dict) -> torch.Tensor:
    """Match low-rank effective updates without forming dense matrices."""
    losses = []
    for name, (down, up) in generated.items():
        target_down, target_up = target[name]
        stacked_down = torch.cat((down, target_down), dim=0)
        stacked_up = torch.cat((up, -target_up), dim=1)
        gram = stacked_up.T @ stacked_up
        down_gram = stacked_down @ stacked_down.T
        residual = (gram * down_gram).sum().clamp_min(0)
        target_norm = ((target_up.T @ target_up) * (target_down @ target_down.T)).sum()
        losses.append(residual / target_norm.clamp_min(1e-8))
    return torch.stack(losses).mean()


def save_generated(path: Path, factors: dict) -> None:
    state = {}
    for name, (down, up) in factors.items():
        state[f"{name}.lora_A"] = down.detach().cpu().contiguous()
        state[f"{name}.lora_B"] = up.detach().cpu().contiguous()
    save_file(state, path)


def load_generated(path: Path, layout: list[Projection], rank: int, device: torch.device) -> dict:
    state = load_file(path, device=str(device))
    factors = {}
    for spec in layout:
        down, up = state[f"{spec.name}.lora_A"], state[f"{spec.name}.lora_B"]
        if down.shape != (rank, spec.inputs) or up.shape != (spec.outputs, rank):
            raise ValueError(f"Generated adapter shape mismatch for {spec.name}.")
        factors[spec.name] = down, up
    return factors


def add_delta(down: torch.Tensor, up: torch.Tensor, scale: float):
    def apply_delta(module, args, output):
        hidden = args[0].to(dtype=down.dtype)
        delta = functional.linear(functional.linear(hidden, down), up)
        return output + (delta * scale).to(dtype=output.dtype)

    return apply_delta


@contextmanager
def use_generated_adapter(model: nn.Module, factors: dict, scale: float):
    """Apply generated LoRA functionally and remove all hooks on exit."""
    hooks = []
    try:
        for name, (down, up) in factors.items():
            hooks.append(model.get_submodule(name).register_forward_hook(add_delta(down, up, scale)))
        yield
    finally:
        for hook in hooks:
            hook.remove()
