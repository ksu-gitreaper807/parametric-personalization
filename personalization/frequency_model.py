"""Single-forward action serving and independently scalable LoRA components."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence

from personalization.frequency_app import ActionCase, action_menu_prompt, frequency_weight, menu
from personalization.hypernetwork import save_generated, use_generated_adapter
from personalization.literal_writer import LiteralWriter
from personalization.model import chat_input
from personalization.outcome_tasks import Event, FixtureRepo, WRITE_QUERIES


@dataclass(frozen=True)
class Component:
    concept: str
    count: int
    scale: float
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]]


def letter_token_ids(tokenizer, device: torch.device) -> torch.Tensor:
    choices = [tokenizer.encode(label, add_special_tokens=False) for label in "ABCDE"]
    if any(len(tokens) != 1 for tokens in choices):
        raise ValueError("The action app requires single-token option letters.")
    return torch.tensor([tokens[0] for tokens in choices], device=device)


def compose(components: list[Component], strength: float, beta: float, cap: float) -> dict:
    if not components:
        return {}
    selected = [
        (component.factors, component.scale * frequency_weight(component.count, strength, beta, cap))
        for component in components
    ]
    return {
        name: (
            torch.cat([factors[name][0] for factors, _ in selected], dim=0),
            torch.cat([factors[name][1] * weight for factors, weight in selected], dim=1),
        )
        for name in selected[0][0]
    }


def action_logits(model, tokens: dict, letters: torch.Tensor) -> torch.Tensor:
    result = model(**tokens, use_cache=False, logits_to_keep=1)
    return result.logits[:, -1].index_select(-1, letters).float()


def target_margin(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    correct = logits.gather(1, targets[:, None]).squeeze(1)
    wrong = logits.scatter(1, targets[:, None], float("-inf")).amax(dim=1)
    return correct - wrong


def dose_loss(low: torch.Tensor, high: torch.Tensor, targets: torch.Tensor, penalty: float) -> torch.Tensor:
    """Keep the low-dose reading useful while penalizing high-dose margin collapse."""
    answer_loss = (torch.nn.functional.cross_entropy(low, targets)
                   + torch.nn.functional.cross_entropy(high, targets)) / 2
    regression = (target_margin(low, targets).detach() - target_margin(high, targets)).relu().mean()
    return answer_loss + penalty * regression


@torch.inference_mode()
def decide(model, tokenizer, device: torch.device, letters: torch.Tensor, case: ActionCase,
           evidence: str = "", request_start: float | None = None) -> dict:
    started = perf_counter() if request_start is None else request_start
    text = action_menu_prompt(case, evidence)
    batch = chat_input(tokenizer, text, device)
    torch.cuda.synchronize(device)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    logits = action_logits(model, batch, letters[:len(case.choices)])[0]
    end.record()
    scores = logits.tolist()
    elapsed = perf_counter() - started
    return {
        "scores": scores,
        "input_tokens": batch["input_ids"].shape[1],
        "context_window": model.config.max_position_embeddings,
        "gpu_seconds": begin.elapsed_time(end) / 1_000,
        "request_seconds": elapsed,
    }


def component_batch(repo: FixtureRepo, item: Event, step: int, width: int, tokenizer, device: torch.device) -> tuple:
    if item.action_type is None or item.action is None:
        raise ValueError("A component needs a literal action from a historical record.")
    cases = [
        ActionCase(repo, item.action_type, variant, WRITE_QUERIES[item.action_type][variant % 2],
                   menu(repo, item.action_type, ("writer", step, variant)))
        for variant in range(width)
    ]
    sequences = [chat_input(tokenizer, action_menu_prompt(case), device)["input_ids"].squeeze(0) for case in cases]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    inputs = pad_sequence(sequences, batch_first=True, padding_value=pad, padding_side="left")
    mask = pad_sequence([torch.ones_like(row) for row in sequences], batch_first=True, padding_side="left")
    batch = {"input_ids": inputs, "attention_mask": mask, "position_ids": (mask.cumsum(-1) - 1).clamp_min(0)}
    targets = [next(index for index, choice in enumerate(case.choices) if choice.value == item.action) for case in cases]
    labels = torch.tensor(targets, device=device)
    return batch, labels, len(cases[0].choices)


def train_component(model, tokenizer, layout, device: torch.device, dtype, letters: torch.Tensor, repo: FixtureRepo,
                    item: Event, count: int, settings: dict, output: Path) -> tuple[Component, dict]:
    started = perf_counter()
    torch.manual_seed(settings["seed"])
    rank = settings["rank"]
    scale = settings["alpha"] / rank
    writer = LiteralWriter(layout, rank).to(device)
    optimizer = torch.optim.AdamW(writer.parameters(), lr=settings["learning_rate"], weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    losses = []
    dose_pairs = settings.get("dose_training", [])
    for step in range(settings["steps"]):
        batch, targets, choices = component_batch(repo, item, step, settings["batch_size"], tokenizer, device)
        optimizer.zero_grad(set_to_none=True)
        doses = dose_pairs[step % len(dose_pairs)] if dose_pairs else (1.0,)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            predictions = []
            for dose in doses:
                with use_generated_adapter(model, writer.factors(), scale * dose):
                    predictions.append(action_logits(model, batch, letters[:choices]))
            loss = (dose_loss(*predictions, targets, settings["dose_penalty"]) if dose_pairs
                    else torch.nn.functional.cross_entropy(predictions[0], targets))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite component loss for {repo.key}:{item.key}.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.detach().item())
    torch.cuda.synchronize(device)
    seconds = perf_counter() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    factors = {name: tuple(tensor.detach() for tensor in pair) for name, pair in writer.factors().items()}
    save_generated(output, factors)
    return Component(item.action_type, count, scale, factors), {
        "record_id": item.key, "count": count, "training_seconds": seconds,
        "initial_loss": losses[0], "final_loss": losses[-1], "bytes": output.stat().st_size,
    }
