"""Learn which dated observations may contribute to generated LoRA factors."""

from dataclasses import dataclass
from datetime import date

import torch
from torch import nn
from torch.nn import functional

from personalization.context import SCOPES, embed_record
from personalization.hypernetwork import AdapterGenerator, Projection


@dataclass(frozen=True)
class WriteHistory:
    ids: tuple[str, ...]
    records: torch.Tensor

    def to(self, device: torch.device) -> "WriteHistory":
        return WriteHistory(self.ids, self.records.to(device))


@dataclass(frozen=True)
class WriteDecision:
    selected: torch.Tensor
    summary: torch.Tensor
    write_cost: torch.Tensor
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]]


def encode_write_history(history: list[dict], cutoff: str, width: int) -> WriteHistory:
    """Read eligible text, relative age, and provenance without write labels."""
    eligible = sorted(
        (row for row in history if row["date"] < cutoff),
        key=lambda row: (row["date"], row["id"]),
    )
    if not eligible:
        return WriteHistory((), torch.empty((0, width + 2)))
    newest = date.fromisoformat(eligible[-1]["date"])
    span = max(1, (newest - date.fromisoformat(eligible[0]["date"])).days)
    rows = []
    for row in eligible:
        age = (newest - date.fromisoformat(row["date"])).days / span
        provenance = float(row["source"] == "observed")
        rows.append(torch.cat((
            embed_record(f"{row['topic']} {row['text']}", width),
            torch.tensor([age, provenance]),
        )))
    return WriteHistory(tuple(row["id"] for row in eligible), torch.stack(rows))


def bounded_writes(logits: torch.Tensor, budget: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Use an exact write mask forward and a sigmoid surrogate backward."""
    if budget < 1:
        raise ValueError("The write budget must be positive.")
    selected = torch.zeros_like(logits, dtype=torch.bool)
    best = logits.argsort(descending=True, stable=True)[:budget]
    selected[best] = logits[best] > 0
    soft = logits.sigmoid()
    return selected, selected.to(logits.dtype) + (soft - soft.detach())


class SelectiveAdapter(nn.Module):
    """Choose records from history, then generate a rank-constrained update."""

    def __init__(self, layout: list[Projection], settings: dict) -> None:
        super().__init__()
        self.width = settings["width"]
        self.budget = settings["write_budget"]
        self.temperature = settings["infonce_temperature"]
        if self.budget < 1 or self.temperature <= 0:
            raise ValueError("The write budget and InfoNCE temperature must be positive.")
        latent = settings["latent"]
        self.generator = AdapterGenerator(layout, settings)
        self.record_encoder = nn.Sequential(nn.Linear(self.width + 2, latent), nn.Tanh())
        self.write_logit = nn.Linear(latent, 1)
        nn.init.constant_(self.write_logit.bias, 0.25)
        self.slots = nn.Linear(latent, len(SCOPES))
        self.predict_future = nn.Linear(len(SCOPES) * (self.width + 2) + self.width, latent)
        self.encode_answer = nn.Linear(self.width, latent, bias=False)

    @property
    def scale(self) -> float:
        return self.generator.scale

    def forward(self, history: WriteHistory, *, write_all: bool = False) -> WriteDecision:
        encoded = self.record_encoder(history.records)
        logits = self.write_logit(encoded).squeeze(-1)
        if write_all:
            selected = torch.ones_like(logits, dtype=torch.bool)
            weights = selected.to(logits.dtype)
            cost = logits.new_zeros(())
        else:
            selected, weights = bounded_writes(logits, self.budget)
            cost = logits.sigmoid().sum() / max(1, len(logits))
        assignment = self.slots(encoded).softmax(dim=-1) * weights[:, None]
        summary = (assignment.T @ history.records) / assignment.sum(dim=0).unsqueeze(-1).clamp_min(1.0)
        active = weights.sum().clamp(0, 1)
        factors = {
            name: (down, up * active)
            for name, (down, up) in self.generator.factors_from_summary(summary).items()
        }
        return WriteDecision(selected, summary, cost, factors)

    def future_loss(self, summary: torch.Tensor, query: torch.Tensor, options: torch.Tensor) -> torch.Tensor:
        """Predict the positive continuation, indexed first, among task-matched alternatives."""
        query_state = functional.normalize(self.predict_future(torch.cat((summary.flatten(), query))), dim=0)
        answers = functional.normalize(self.encode_answer(options), dim=-1)
        scores = (answers @ query_state) / self.temperature
        target = torch.zeros(1, dtype=torch.long, device=scores.device)
        return functional.cross_entropy(scores.unsqueeze(0), target)
