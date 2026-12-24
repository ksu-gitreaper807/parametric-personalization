"""Learn a history write policy from executable outcomes."""

from dataclasses import dataclass
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional

from personalization.outcome_checks import write_utility
from personalization.outcome_tasks import CUTOFF, FixtureRepo, events, paraphrased_training_events
from personalization.write_policy import WriteHistory, bounded_writes, encode_write_history


@dataclass(frozen=True)
class OutcomeEpisode:
    history: WriteHistory
    labels: torch.Tensor
    contrasts: tuple[tuple[int, tuple[int, ...]], ...]


class OutcomeGate(nn.Module):
    def __init__(self, settings: dict) -> None:
        super().__init__()
        self.budget = settings["write_budget"]
        self.width = settings["gate_width"]
        self.threshold = 0.0
        hidden = settings["gate_hidden"]
        self.classifier = nn.Sequential(nn.Linear(self.width + 2, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, history: WriteHistory) -> torch.Tensor:
        return self.classifier(history.records).squeeze(-1)

    @torch.no_grad()
    def select(self, repo: FixtureRepo) -> list[str]:
        encoded = encode_write_history([item.observation() for item in events(repo)], CUTOFF, self.width)
        selected, _ = bounded_writes(self(encoded) - self.threshold, self.budget)
        return [key for key, keep in zip(encoded.ids, selected.tolist(), strict=True) if keep]


def episode_for(repo: FixtureRepo, width: int, paraphrase: bool = False) -> OutcomeEpisode:
    source = paraphrased_training_events(repo) if paraphrase else events(repo)
    items = {item.key: item for item in source}
    history = encode_write_history([item.observation() for item in items.values()], CUTOFF, width)
    ordered = [items[key] for key in history.ids]
    labels = [float(write_utility(repo, item).ok) for item in ordered]
    failed_actions = [index for index, item in enumerate(ordered) if item.action_type is not None and not labels[index]]
    contrasts = []
    for index, label in enumerate(labels):
        if label:
            same_task = [other for other in failed_actions if ordered[other].action_type == ordered[index].action_type]
            negative = same_task or failed_actions
            if negative:
                contrasts.append((index, tuple(negative)))
    return OutcomeEpisode(history, torch.tensor(labels), tuple(contrasts))


@torch.no_grad()
def calibrate_gate(gate: OutcomeGate, validation: list[OutcomeEpisode]) -> float:
    """Choose a utility threshold from validation, charging twice for a bad write."""
    scores = [(gate(episode.history), episode.labels) for episode in validation]
    thresholds = {0.0, *(value for logits, _ in scores for value in logits.tolist())}
    thresholds.add(min(thresholds) - 1.0)

    def utility(threshold: float) -> tuple:
        good = bad = 0
        for logits, labels in scores:
            selected, _ = bounded_writes(logits - threshold, gate.budget)
            good += int((selected & labels.bool()).sum())
            bad += int((selected & ~labels.bool()).sum())
        return good - 2 * bad, -bad, -abs(threshold), threshold

    gate.threshold = max(thresholds, key=utility)
    return gate.threshold


def contrastive_write_loss(scores: torch.Tensor, contrasts: tuple, temperature: float) -> torch.Tensor:
    """Rank each useful record above failed-action records, excluding other positives."""
    if temperature <= 0:
        raise ValueError("Contrastive temperature must be positive.")
    if not contrasts:
        return scores.sum() * 0
    losses = []
    for positive, negatives in contrasts:
        candidates = scores[[positive, *negatives]] / temperature
        losses.append(torch.logsumexp(candidates, dim=0) - candidates[0])
    return torch.stack(losses).mean()


def fit_gate(episodes: list[OutcomeEpisode], settings: dict, use_infonce: bool) -> tuple[OutcomeGate, dict]:
    torch.manual_seed(settings["seed"])
    gate = OutcomeGate(settings)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=settings["gate_lr"], weight_decay=0)
    order = list(episodes)
    rng = random.Random(settings["seed"])
    started = perf_counter()
    trace = []
    for epoch in range(settings["gate_epochs"]):
        rng.shuffle(order)
        bce_total = contrastive_total = 0.0
        for episode in order:
            optimizer.zero_grad(set_to_none=True)
            scores = gate(episode.history)
            bce = functional.binary_cross_entropy_with_logits(scores, episode.labels)
            loss = bce + settings["write_cost"] * scores.sigmoid().mean()
            if use_infonce:
                contrastive = contrastive_write_loss(scores, episode.contrasts, settings["infonce_temperature"])
                loss = loss + settings["infonce_weight"] * contrastive
                contrastive_total += contrastive.detach().item()
            loss.backward()
            optimizer.step()
            bce_total += bce.detach().item()
        trace.append({"epoch": epoch + 1, "bce": bce_total / len(order), "infonce": contrastive_total / len(order)})
    return gate.eval(), {"training_seconds": perf_counter() - started, "trace": trace}
