"""Encode structured, bounded observations into a compact tensor."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import blake2b
import re

import torch
from torch import nn
from torch.nn import functional


SCOPES = ("stable", "recent", "episodic", "uncertainty")
STATUS_WEIGHT = {"active": 1.0, "uncertain": 0.5, "contradictory": 0.35, "outdated": 0.25}


@dataclass(frozen=True)
class EncodedHistory:
    records: torch.Tensor
    weights: torch.Tensor
    mask: torch.Tensor

    def to(self, device: torch.device) -> "EncodedHistory":
        return EncodedHistory(self.records.to(device), self.weights.to(device), self.mask.to(device))


def embed_record(text: str, width: int) -> torch.Tensor:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    features = tokens + [f"{first}_{second}" for first, second in zip(tokens, tokens[1:])]
    vector = torch.zeros(width, dtype=torch.float32)
    for feature in features:
        digest = blake2b(feature.encode("utf-8"), digest_size=8).digest()
        key = int.from_bytes(digest, "little")
        vector[(key >> 1) % width] += 1 if key & 1 else -1
    return functional.normalize(vector, dim=0)


def encode_history(history: list[dict], as_of: str, width: int, limit: int) -> EncodedHistory:
    """Return a scope × record × feature tensor, independent of user identity."""
    if min(width, limit) < 1:
        raise ValueError("Context width and per-scope record limit must be positive.")
    grouped = defaultdict(list)
    for row in sorted(history, key=lambda row: (row["date"], row["id"]), reverse=True):
        if row["date"] >= as_of:
            continue
        scope = row["scope"] if row["status"] == "active" else "uncertainty"
        if scope not in SCOPES:
            raise ValueError(f"Unknown observation scope: {scope}")
        if len(grouped[scope]) < limit:
            grouped[scope].append(row)
    records = torch.zeros((len(SCOPES), limit, width + 2))
    weights = torch.zeros((len(SCOPES), limit))
    mask = torch.zeros((len(SCOPES), limit), dtype=torch.bool)
    for scope_index, scope in enumerate(SCOPES):
        for position, row in enumerate(grouped[scope]):
            confidence = float(row["confidence"])
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("Observation confidence must lie in [0, 1].")
            records[scope_index, position, :width] = embed_record(f"{row['topic']} {row['text']}", width)
            records[scope_index, position, width:] = torch.tensor([confidence, float(row["source"] == "observed")])
            weights[scope_index, position] = confidence * STATUS_WEIGHT[row["status"]]
            mask[scope_index, position] = True
    return EncodedHistory(records, weights, mask)


class ContextPool(nn.Module):
    """Compare confidence-weighted averaging against trainable attention."""

    def __init__(self, width: int, mode: str) -> None:
        super().__init__()
        if mode not in {"mean", "attention"}:
            raise ValueError("Context pooling must be mean or attention.")
        self.attention = nn.Linear(width + 2, 1, bias=False) if mode == "attention" else None

    def forward(self, context: EncodedHistory) -> torch.Tensor:
        weights = context.weights
        if self.attention is not None:
            logits = self.attention(context.records).squeeze(-1).masked_fill(~context.mask, -1e9)
            weights = weights * torch.exp(logits - logits.amax(dim=-1, keepdim=True))
        totals = weights.sum(dim=-1, keepdim=True)
        return (context.records * weights.unsqueeze(-1)).sum(dim=-2) / totals.clamp_min(1e-8)
