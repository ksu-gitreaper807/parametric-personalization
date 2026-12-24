"""Measure selective LoRA memory against retrieved memories on an assembled application."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence

from personalization.adapters import frozen_snapshot
from personalization.experiment import generate, hardware, read_json, record
from personalization.harbor_checks import assess
from personalization.harbor_memory import ARMS, PLAYBOOK, code_prompt, feature_prompt, history, repair_prompt
from personalization.harbor_patches import InvalidPatch, validate_patch
from personalization.harbor_public import probe
from personalization.harbor_retention import choose_lessons
from personalization.harbor_study import writer_digest
from personalization.harbor_tasks import PHASES
from personalization.hypernetwork import projection_layout, save_generated, use_generated_adapter
from personalization.literal_writer import LiteralWriter, merged_weights
from personalization.model import ModelConfig, load_base
from personalization.train import completion_batch


CODE_OPEN = "\x60\x60\x60python\n"
CODE_CLOSE = "\n\x60\x60\x60"


def training_examples(lessons) -> list[tuple[str, str]]:
    examples = []
    for lesson in lessons:
        examples.append((f"Summarize the durable HarborOps {lesson.module} engineering practice.", lesson.guide))
        for example in lesson.exercises:
            reply = CODE_OPEN + example.implementation + CODE_CLOSE
            for project in ("HarborOps", "HarborOps maintenance"):
                prompt = code_prompt(project, lesson.module, example.signature, example.task)
                examples.append((prompt + "\nReturn the requested implementation.", reply))
    return examples


def train_adapter(model, tokenizer, device, dtype, lessons, settings, path):
    if not lessons:
        raise RuntimeError("Labelled development gate abstained on every historical record.")
    torch.manual_seed(settings["seed"])
    layout = projection_layout(model, settings["target_modules"])
    writer = LiteralWriter(layout, settings["rank"]).to(device)
    before = writer_digest(writer)
    scale = settings["alpha"] / settings["rank"]
    optimizer = torch.optim.AdamW(writer.parameters(), lr=settings["write_lr"], weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    samples, rng, losses = [], random.Random(settings["seed"]), []
    examples = training_examples(lessons)
    torch.cuda.synchronize(device)
    started = perf_counter()
    for prompt, reply in examples:
        samples.append(completion_batch(tokenizer, device, prompt, reply, settings["max_sequence_tokens"]))
    order = []
    for step in range(settings["write_steps"]):
        if len(order) < settings["write_batch"]:
            order = list(range(len(samples)))
            rng.shuffle(order)
        mini_batch = [samples[order.pop()] for _ in range(settings["write_batch"])]
        inputs = [item["input_ids"][0] for item in mini_batch]
        labels = [item["labels"][0] for item in mini_batch]
        optimizer.zero_grad(set_to_none=True)
        with use_generated_adapter(model, writer.factors(), scale), torch.autocast("cuda", dtype=dtype):
            loss = model(input_ids=pad_sequence(inputs, batch_first=True, padding_value=tokenizer.pad_token_id),
                         labels=pad_sequence(labels, batch_first=True, padding_value=-100),
                         attention_mask=pad_sequence([torch.ones_like(row) for row in inputs], batch_first=True),
                         use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("The selective write produced a non-finite loss.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.detach().item())
        if (step + 1) % 24 == 0:
            print(f"Write step {step + 1}/{settings['write_steps']}, loss {loss.item():.3f}", flush=True)
    torch.cuda.synchronize(device)
    seconds = perf_counter() - started
    after = writer_digest(writer)
    if before == after:
        raise RuntimeError("Training left the LoRA weights unchanged.")
    save_generated(path, writer.factors())
    return writer, {"seconds": seconds, "before": before, "after": after, "bytes": path.stat().st_size,
                    "examples": len(examples), "losses": losses}


def attempt(model, tokenizer, device, prompt, feature, sources, max_new_tokens: int) -> dict:
    response = generate(model, tokenizer, device, prompt, max_new_tokens, measure_cuda=True,
                        assistant_prefix=CODE_OPEN, stop_strings=(CODE_CLOSE,))
    started = perf_counter()
    try:
        patch = validate_patch(feature, response["response"])
    except InvalidPatch as error:
        patch, feedback = None, str(error)
    else:
        feedback = probe({**sources, feature.name: patch}, feature.name)
    return {"prompt_sha256": sha256(prompt.encode()).hexdigest(), "patch": patch, "feedback": feedback,
            "check_seconds": perf_counter() - started, **response}


def implement(model, tokenizer, device, feature, lesson, sources, max_new_tokens: int) -> dict:
    prompt = feature_prompt(feature, lesson)
    first = attempt(model, tokenizer, device, prompt, feature, sources, max_new_tokens)
    attempts, selected = [first], first["patch"]
    if first["feedback"]:
        revision = repair_prompt(prompt, first["response"], first["feedback"])
        second = attempt(model, tokenizer, device, revision, feature, sources, max_new_tokens)
        attempts.append(second)
        if second["patch"] and (not selected or not second["feedback"]):
            selected = second["patch"]
    return {"feature": feature.name, "module": feature.module, "initial_prompt": prompt,
            "retrieved": lesson.key if lesson else None, "attempts": attempts, "selected_patch": selected}


def run(config: ModelConfig, settings: dict, output: Path) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("The selective HarborOps benchmark requires CUDA.")
    device = torch.device("cuda:0")
    model, tokenizer = load_base(config, device)
    before = frozen_snapshot(model)
    gate_started = perf_counter()
    selected, gate = choose_lessons(history(), settings)
    gate["seconds"] = perf_counter() - gate_started
    record(output / "selection.json", gate)
    print(f"Selected {len(selected)} historical records with the InfoNCE gate", flush=True)
    writer, training = train_adapter(model, tokenizer, device, getattr(torch, config.dtype), selected, settings,
                                     output / "selective.safetensors")
    record(output / "training.json", training)
    retrieved = {item.module: item for item in PLAYBOOK}
    rows, merges, release = [], [], {arm: {} for arm in ARMS}
    for phase, features in enumerate(PHASES, start=1):
        order = list(ARMS)
        random.Random(settings["seed"] + phase).shuffle(order)
        for arm in order:
            torch.cuda.synchronize(device)
            started = perf_counter()
            if arm == "selective-short":
                context = merged_weights(model, writer.factors(), settings["alpha"] / settings["rank"])
            else:
                context = nullcontext()
            with context:
                torch.cuda.synchronize(device)
                merges.append({"arm": arm, "phase": phase,
                               "seconds": perf_counter() - started if arm == "selective-short" else 0.0})
                for feature in features:
                    lesson = retrieved[feature.module] if arm == "retrieval" else None
                    row = implement(model, tokenizer, device, feature, lesson, release[arm], config.max_new_tokens)
                    rows.append(dict(row, phase=phase, arm=arm))
                    if source := row["selected_patch"]:
                        release[arm][feature.name] = source
                        path = output / "releases" / arm / feature.module / f"{feature.name}.py"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(source, encoding="utf-8")
            print(f"Milestone {phase}, {arm}, {len(release[arm])} cumulative patches accepted", flush=True)
            record(output / "progress.json", {"rows": rows, "merges": merges, "release": release})
    after = frozen_snapshot(model)
    if before != after:
        raise RuntimeError("The base checkpoint changed during the comparison.")
    return {"experiment": "harbor-selective-v1", "model": asdict(config), "settings": settings,
            "environment": hardware(device), "base_before": before, "base_after": after, "gate": gate,
            "training": training, "merges": merges, "rows": rows, "release": release,
            "evaluation": {arm: assess(release[arm]) for arm in ARMS}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-coder-t4.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/harbor-selective.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    record(args.output_dir / "result.json", run(ModelConfig.read(args.model), read_json(args.config), args.output_dir))


if __name__ == "__main__":
    main()
