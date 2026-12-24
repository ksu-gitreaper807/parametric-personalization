"""Write retained literal actions into a per-repository LoRA."""

import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from personalization.hypernetwork import Projection, save_generated, use_generated_adapter
from personalization.outcome_tasks import Event, WRITE_QUERIES, action_prompt
from personalization.train import completion_batch


class LiteralWriter(nn.Module):
    def __init__(self, layout: list[Projection], rank: int) -> None:
        super().__init__()
        self.names = [item.name for item in layout]
        self.down = nn.ParameterList(
            nn.Parameter(torch.randn(rank, item.inputs) / item.inputs**0.5) for item in layout
        )
        self.up = nn.ParameterList(nn.Parameter(torch.zeros(item.outputs, rank)) for item in layout)

    def factors(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {name: (down, up) for name, down, up in zip(self.names, self.down, self.up, strict=True)}


@contextmanager
def merged_weights(model: nn.Module, factors: dict, scale: float):
    """Serve one materialized adapter and restore the exact base parameters."""
    saved = []
    try:
        with torch.no_grad():
            for name, (down, up) in factors.items():
                module = model.get_submodule(name)
                original = module.weight
                saved.append((module, original))
                replacement = original.float().addmm(up.float(), down.float(), alpha=scale).to(original.dtype)
                module.weight = nn.Parameter(replacement, requires_grad=False)
        yield
    finally:
        for module, original in saved:
            module.weight = original


def literal_batches(tokenizer, device: torch.device, selected: list[Event], max_tokens: int) -> list[dict]:
    examples = [item for item in selected if item.action_type is not None and item.action is not None]
    if not examples:
        return []
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    batches = []
    for wording in range(2):
        sequences = [
            completion_batch(tokenizer, device, action_prompt(WRITE_QUERIES[item.action_type][wording]),
                             json.dumps({"answer": item.action}), max_tokens)
            for item in examples
        ]
        input_ids = [item["input_ids"].squeeze(0) for item in sequences]
        labels = [item["labels"].squeeze(0) for item in sequences]
        batches.append({
            "input_ids": pad_sequence(input_ids, batch_first=True, padding_value=pad),
            "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
            "attention_mask": pad_sequence([torch.ones_like(row) for row in input_ids], batch_first=True),
        })
    return batches


def fit_writer(model, tokenizer, layout, device: torch.device, dtype, selected: list[Event],
               settings: dict, path: Path) -> dict:
    torch.manual_seed(settings["seed"])
    rank = settings["writer_rank"]
    writer = LiteralWriter(layout, rank).to(device)
    scale = settings["writer_alpha"] / rank
    torch.cuda.synchronize(device)
    started = perf_counter()
    batches = literal_batches(tokenizer, device, selected, settings["max_sequence_tokens"])
    count = len(batches[0]["input_ids"]) if batches else 0
    optimizer = torch.optim.AdamW(writer.parameters(), lr=settings["writer_lr"], weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    losses = []
    torch.cuda.reset_peak_memory_stats(device)
    if batches:
        for step in range(settings["writer_steps"]):
            optimizer.zero_grad(set_to_none=True)
            with use_generated_adapter(model, writer.factors(), scale), torch.autocast(
                "cuda", dtype=dtype, enabled=dtype != torch.float32,
            ):
                loss = model(**batches[step % len(batches)], use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite literal writer loss.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach().item())
    torch.cuda.synchronize(device)
    duration = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_generated(path, writer.factors())
    return {
        "writer_seconds": duration,
        "writer_peak_allocated_bytes": peak,
        "examples_per_step": count,
        "steps": len(losses),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "adapter_bytes": path.stat().st_size,
    }
