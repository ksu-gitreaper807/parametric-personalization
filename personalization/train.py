"""Train per-user LoRA adapters with assistant-only loss."""

import argparse
from dataclasses import asdict
import gc
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import random
from time import perf_counter

from torch.nn import functional
import torch

from personalization.adapters import attach, frozen_snapshot
from personalization.experiment import hardware, read_json, record
from personalization.model import ModelConfig, chat_input, choice_logits, load_base
from personalization.supervision import decision_sample, training_samples


def completion_batch(tokenizer, device, prompt, reply, max_tokens, eos=True):
    prefix = chat_input(tokenizer, prompt, device)["input_ids"]
    suffix = tokenizer(reply, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    if eos:
        end = torch.tensor([[tokenizer.eos_token_id]], device=device)
        suffix = torch.cat((suffix, end), dim=1)
    inputs = torch.cat((prefix, suffix), dim=1)
    if inputs.shape[1] > max_tokens:
        raise ValueError(f"Training sequence uses {inputs.shape[1]} tokens, exceeding {max_tokens}.")
    labels = torch.cat((torch.full_like(prefix, -100), suffix), dim=1)
    return {"input_ids": inputs, "labels": labels}


def loss_for(model, tokenizer, device, sample, settings):
    prompt, target, rejected = sample
    batch = completion_batch(tokenizer, device, prompt, target, settings["max_sequence_tokens"])
    loss = model(**batch, use_cache=False).loss
    if rejected and settings["objective"] == "sft_plus_pairwise":
        preferred = json.loads(target)["answer"]
        scores = choice_logits(model, tokenizer, device, prompt, (preferred, rejected))
        loss = loss + functional.softplus(-settings["preference_beta"] * (scores[0] - scores[1]))
    return loss


def train_user(model, tokenizer, user: dict, device: torch.device, config: ModelConfig, settings: dict,
               dataset: dict, dataset_digest: str, output: Path) -> None:
    torch.manual_seed(settings["seed"])
    rng = random.Random(settings["seed"])
    model = attach(model, config, settings)
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not trainable or any(".lora_" not in name for name in trainable):
        raise RuntimeError("Expected only LoRA tensors to be trainable.")
    before = frozen_snapshot(model)
    optimizer = torch.optim.AdamW(trainable.values(), lr=settings["learning_rate"], weight_decay=0.0)
    amp_dtype = getattr(torch, config.dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    samples = training_samples(user["training"])
    validation = [decision_sample(task) for task in user["validation"]]
    accumulation = settings["gradient_accumulation"]
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    history = []
    for epoch in range(settings["epochs"]):
        model.train()
        rng.shuffle(samples)
        training_total = 0.0
        for offset in range(0, len(samples), accumulation):
            group = samples[offset:offset + accumulation]
            optimizer.zero_grad(set_to_none=True)
            for sample in group:
                with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype != torch.float32):
                    loss = loss_for(model, tokenizer, device, sample, settings)
                if not torch.isfinite(loss):
                    raise RuntimeError("Encountered a non-finite training loss.")
                scaler.scale(loss / len(group)).backward()
                training_total += loss.detach().item()
            scaler.step(optimizer)
            scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            validation_total = sum(loss_for(model, tokenizer, device, sample, settings).item() for sample in validation)
        row = {
            "epoch": epoch + 1, "training_loss": training_total / len(samples),
            "validation_loss": validation_total / len(validation),
        }
        history.append(row)
        print(user["id"], json.dumps(row), flush=True)

    torch.cuda.synchronize(device)
    training_seconds = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device)
    after = frozen_snapshot(model)
    if after != before:
        raise RuntimeError("Frozen base tensors changed during adapter training.")
    model.save_pretrained(output, safe_serialization=True)
    record(output / "training.json", {
        "user_id": user["id"], "model": asdict(config), "settings": settings,
        "dataset": dataset["metadata"], "dataset_sha256": dataset_digest,
        "training_ids": [row["id"] for row in user["training"]],
        "validation_ids": [row["id"] for row in user["validation"]],
        "test_ids": [row["id"] for row in user["test"]],
        "environment": {**hardware(device), "peft": version("peft")},
        "adapter_bytes": (output / "adapter_model.safetensors").stat().st_size,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable.values()),
        "frozen_sha256_before": before, "frozen_sha256_after": after,
        "epochs": history, "training_seconds": training_seconds, "training_peak_allocated_bytes": peak,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-t4.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/lora-sft.json"))
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic-v1.json"))
    parser.add_argument("--users", nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required. Select a GPU runtime in Colab.")
    device = torch.device("cuda:0")
    config = ModelConfig.read(args.model)
    settings = read_json(args.config)
    if settings["objective"] not in {"sft", "sft_plus_pairwise"}:
        parser.error("Unsupported training objective.")
    if min(settings["epochs"], settings["gradient_accumulation"], settings["rank"]) < 1:
        parser.error("Epochs, gradient accumulation, and rank must be positive.")
    dataset = read_json(args.dataset)
    digest = sha256(args.dataset.read_bytes()).hexdigest()
    users = [user for user in dataset["users"] if not args.users or user["id"] in args.users]
    if not users or args.users and {user["id"] for user in users} != set(args.users):
        parser.error("Select valid user IDs from the dataset.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        for user in users:
            model, tokenizer = load_base(config, device)
            train_user(model, tokenizer, user, device, config, settings, dataset, digest, args.output_dir / user["id"])
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError as error:
        parser.exit(1, f"CUDA out of memory. Try a smaller checkpoint with a new run directory: {error}\n")


if __name__ == "__main__":
    main()
