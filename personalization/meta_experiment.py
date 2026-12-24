"""Train and test context-to-LoRA generators on disjoint synthetic users."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter

from safetensors.torch import load_file, save_file
import torch

from personalization.adapters import frozen_snapshot
from personalization.context import encode_history
from personalization.evaluation import aggregate, evaluation_prompt, score_response
from personalization.experiment import generate, hardware, read_json, record, score_choices
from personalization.hypernetwork import (
    AdapterGenerator, effective_delta_loss, load_factors, projection_layout, save_generated, use_generated_adapter,
)
from personalization.model import ModelConfig, load_base
from personalization.supervision import decision_sample
from personalization.train import completion_batch


def context_for(user: dict, settings: dict, cutoff: str, device: torch.device):
    return encode_history(user["training"], cutoff, settings["width"], settings["per_scope_limit"]).to(device)


def validate_users(settings: dict, users: dict) -> None:
    train_ids, test_ids = (set(settings[key]) for key in ("meta_train_users", "meta_test_users"))
    if not train_ids or not test_ids or train_ids & test_ids or not (train_ids | test_ids).issubset(users):
        raise ValueError("Meta-training and meta-test users must exist and be disjoint.")


def train(args, model, tokenizer, config, dataset, dataset_digest, settings, generator, device):
    users = {user["id"]: user for user in dataset["users"]}
    train_users = [users[user_id] for user_id in settings["meta_train_users"]]
    cutoff = dataset["metadata"]["validation_start"]
    histories = {user["id"]: context_for(user, settings, cutoff, device) for user in train_users}
    if args.method == "imitation":
        if args.adapters is None:
            raise ValueError("Imitation requires --adapters.")
        targets = {}
        for user in train_users:
            path = args.adapters / user["id"]
            manifest = read_json(path / "training.json")
            if manifest["dataset_sha256"] != dataset_digest or manifest["model"] != asdict(config):
                raise ValueError("Imitation targets must match the dataset digest and checkpoint configuration.")
            targets[user["id"]] = load_factors(path, generator.layout, generator.rank, generator.scale, device)
        examples = [(user["id"], None) for user in train_users]
    else:
        examples = []
        for user in train_users:
            for task in user["validation"]:
                prompt, answer, _ = decision_sample(task)
                examples.append((user["id"], completion_batch(
                    tokenizer, device, prompt, answer, settings["max_sequence_tokens"],
                )))
    before = frozen_snapshot(model)
    optimizer = torch.optim.AdamW(generator.parameters(), lr=settings[f"{args.method}_lr"], weight_decay=0)
    mixed_dtype = getattr(torch, config.dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=args.method == "behavior" and mixed_dtype == torch.float16)
    rng = random.Random(settings["seed"])
    history = []
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    for epoch in range(settings[f"{args.method}_epochs"]):
        rng.shuffle(examples)
        total = 0.0
        for user_id, batch in examples:
            optimizer.zero_grad(set_to_none=True)
            factors = generator(histories[user_id])
            if args.method == "imitation":
                loss = effective_delta_loss(factors, targets[user_id])
            else:
                with use_generated_adapter(model, factors, generator.scale), torch.autocast(
                    "cuda", dtype=mixed_dtype, enabled=mixed_dtype != torch.float32,
                ):
                    loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError("The hypernetwork produced a non-finite training loss.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach().item()
        history.append({"epoch": epoch + 1, "loss": total / len(examples)})
        if (epoch + 1) % 5 == 0 or args.method == "behavior":
            print(f"{args.method}: {history[-1]}", flush=True)
    torch.cuda.synchronize(device)
    duration = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device)
    after = frozen_snapshot(model)
    if before != after:
        raise RuntimeError("Frozen base tensors changed during meta-training.")
    return {
        "method": args.method, "model": asdict(config), "dataset_sha256": dataset_digest, "settings": settings,
        "dataset": dataset["metadata"], "environment": hardware(device),
        "base_digest_before": before, "base_digest_after": after,
        "optimizer_examples": len(examples), "training_trace": history,
        "training_seconds": duration, "training_peak_allocated_bytes": peak,
    }


@torch.inference_mode()
def evaluate(args, model, tokenizer, config, dataset, dataset_digest, settings, generator, device):
    manifest = read_json(args.checkpoint / "training.json")
    if manifest["dataset_sha256"] != dataset_digest or manifest["model"] != asdict(config) or manifest["settings"] != settings:
        raise ValueError("The checkpoint and evaluation configurations differ.")
    generator.load_state_dict(load_file(args.checkpoint / "generator.safetensors", device=str(device)))
    generator.eval()
    evaluation = read_json(args.pilot)
    rows, encoding_costs = [], {}
    generate(model, tokenizer, device, "Reply with OK.", 4)
    for user in dataset["users"]:
        user_id = user["id"]
        if user_id not in settings["meta_test_users"]:
            continue
        started = perf_counter()
        context = context_for(user, settings, dataset["metadata"]["validation_start"], device)
        torch.cuda.synchronize(device)
        encoded = perf_counter()
        factors = generator(context)
        torch.cuda.synchronize(device)
        duration = perf_counter() - encoded
        output = args.output.with_suffix("") / "generated" / user_id
        output.mkdir(parents=True, exist_ok=False)
        weights = output / "adapter.safetensors"
        save_generated(weights, factors)
        record(output / "adapter.json", {
            "user_id": user_id, "model": asdict(config), "dataset_sha256": dataset_digest,
            "method": manifest["method"], "settings": settings, "scale": generator.scale,
            "context_cutoff": dataset["metadata"]["validation_start"],
        })
        encoding_costs[user_id] = {
            "encoding_seconds": encoded - started,
            "adapter_generation_seconds": duration,
            "generated_factor_bytes": weights.stat().st_size,
        }
        with use_generated_adapter(model, factors, generator.scale):
            for task in user["test"]:
                if args.tasks and task["id"] not in args.tasks:
                    continue
                prompt = evaluation_prompt(task)
                result = generate(model, tokenizer, device, prompt, evaluation["max_new_tokens"])
                rows.append({
                    "arm": "G", "user_id": user_id, "task_id": task["id"], "domain": task["domain"],
                    "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
                    "retrieved_ids": [], "adapter_user_id": user_id,
                    **result, **score_choices(model, tokenizer, device, prompt, task),
                    **score_response(task, result["response"]),
                })
    if not rows:
        raise ValueError("No meta-test tasks matched.")
    return {
        "experiment": "generated-personalization", "split": "test", "dataset": dataset["metadata"],
        "dataset_sha256": dataset_digest, "model": asdict(config), "environment": hardware(device),
        "settings": evaluation, "user_ids": list(encoding_costs), "metrics": {"G": aggregate(rows)},
        "generator": manifest, "adapter_generation": encoding_costs, "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--method", choices=("imitation", "behavior"), default="imitation")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapters", type=Path)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-t4.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/hyper.json"))
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic-v1.json"))
    parser.add_argument("--pilot", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--pool", choices=("mean", "attention"))
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required.")
    device = torch.device("cuda:0")
    config = ModelConfig.read(args.model)
    settings, dataset = read_json(args.config), read_json(args.dataset)
    if args.pool:
        settings["pool"] = args.pool
    validate_users(settings, {user["id"]: user for user in dataset["users"]})
    digest = sha256(args.dataset.read_bytes()).hexdigest()
    model, tokenizer = load_base(config, device)
    torch.manual_seed(settings["seed"])
    generator = AdapterGenerator(projection_layout(model, settings["target_modules"]), settings).to(device)
    if args.action == "train":
        args.checkpoint.mkdir(parents=True, exist_ok=False)
        manifest = train(args, model, tokenizer, config, dataset, digest, settings, generator, device)
        path = args.checkpoint / "generator.safetensors"
        save_file({name: tensor.cpu() for name, tensor in generator.state_dict().items()}, path)
        manifest["generator_bytes"] = path.stat().st_size
        record(args.checkpoint / "training.json", manifest)
    else:
        if args.output is None:
            parser.error("Evaluation requires --output.")
        result = evaluate(args, model, tokenizer, config, dataset, digest, settings, generator, device)
        record(args.output, result)
        print(result["metrics"], flush=True)


if __name__ == "__main__":
    main()
