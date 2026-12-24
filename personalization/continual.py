"""Replay a preference change under four adapter publication schedules."""

import argparse
from dataclasses import asdict
import gc
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from safetensors.torch import load_file
import torch

from personalization.adapters import open_user_adapter
from personalization.evaluation import evaluation_prompt, score_response
from personalization.experiment import generate, hardware, read_json, record
from personalization.hypernetwork import AdapterGenerator, projection_layout, use_generated_adapter
from personalization.memory import UserMemory, render_memory
from personalization.memory_store import delete, inspect, materialize
from personalization.meta_experiment import context_for
from personalization.model import ModelConfig, load_base
from personalization.supervision import training_samples
from personalization.timeline import POLICIES, day_after, snapshot, versions
from personalization.train import train_user


def tasks_at(user: dict, history: list[dict], stamp: str) -> list[dict]:
    planning = next(task for task in user["test"] if task["id"] == "current-planning-day")
    preferred = next(
        json.loads(answer)["answer"]
        for prompt, answer, _ in training_samples(history) if "preferred now when scheduling" in prompt
    )
    stable = next(task for task in user["test"] if task["id"] == "project-choice")
    return [{**task, "date": stamp} for task in (stable, {**planning, "answer": preferred})]


def output_for(model, tokenizer, device, task, memory=""):
    result = generate(model, tokenizer, device, evaluation_prompt(task, memory), 144)
    return {"task_id": task["id"], **result, **score_response(task, result["response"])}


def run(args, config, dataset, digest, user, training_settings, device):
    observed = {row["id"]: row for row in user["training"]}
    events = [observed[key] for key in ("secondhand-day", "current-day", "travel-rumor")]
    initial = day_after(events[0]["date"], -1)
    schedules = versions(events, initial, args.period)
    snapshots = {
        step["date"]: [row for row in snapshot(user["training"], step["date"]) if row["id"] != "lighting"]
        for step in schedules
    }
    gradient_versions = sorted({
        step["versions"][policy] for step in schedules for policy in POLICIES if policy != "generated"
    })
    for stamp in gradient_versions:
        base, tokenizer = load_base(config, device)
        training_user = {
            "id": user["id"], "training": snapshots[stamp], "validation": [observed["lighting"]["decision"]],
            "test": tasks_at(user, snapshots[stamp], stamp),
        }
        train_user(base, tokenizer, training_user, device, config, training_settings, dataset, digest,
                   args.output_dir / stamp / user["id"])
        del base, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    base, tokenizer = load_base(config, device)
    manifest = read_json(args.generator / "training.json")
    if manifest["dataset_sha256"] != digest or manifest["model"] != asdict(config):
        raise ValueError("The generator and replay configurations differ.")
    settings = manifest["settings"]
    if user["id"] in settings["meta_train_users"]:
        raise ValueError("Select a user held out of generator training.")
    generator = AdapterGenerator(projection_layout(base, settings["target_modules"]), settings).to(device)
    generator.load_state_dict(load_file(args.generator / "generator.safetensors", device=str(device)))
    generator.eval()
    rows = []
    last_stamp = schedules[-1]["date"]
    final_task = tasks_at(user, snapshots[last_stamp], last_stamp)[1]
    external = args.output_dir / "external-memory"
    materialize(external, snapshots[last_stamp])
    with torch.inference_mode():
        for step in schedules:
            stamp = step["date"]
            history = snapshots[stamp]
            memory = UserMemory(history)
            tasks = tasks_at(user, history, stamp)
            for task in tasks:
                rows.append({"date": stamp, "policy": "base", **output_for(base, tokenizer, device, task)})
                evidence = memory.retrieve(task["prompt"], day_after(stamp), 6)
                rows.append({"date": stamp, "policy": "retrieval", **output_for(
                    base, tokenizer, device, task, render_memory(evidence),
                )})
            features = context_for({"training": history}, settings, day_after(stamp), device)
            started = perf_counter()
            factors = generator(features)
            torch.cuda.synchronize()
            generation_seconds = perf_counter() - started
            with use_generated_adapter(base, factors, generator.scale):
                for task in tasks:
                    rows.append({"date": stamp, "policy": "generated", "version": stamp,
                                 "adapter_generation_seconds": generation_seconds,
                                 **output_for(base, tokenizer, device, task)})
    for step in schedules:
        stamp = step["date"]
        tasks = tasks_at(user, snapshots[stamp], stamp)
        per_version = {}
        for policy in ("every", "periodic", "drift"):
            version = step["versions"][policy]
            if version not in per_version:
                base, _ = open_user_adapter(base, args.output_dir / version, config, user["id"], name=f"version-{version}")
                per_version[version] = [output_for(base, tokenizer, device, task) for task in tasks]
            rows.extend({"date": stamp, "policy": policy, "version": version, **row} for row in per_version[version])
    base, _ = open_user_adapter(base, args.output_dir / last_stamp, config, user["id"], name=f"version-{last_stamp}")
    adapter_path = args.output_dir / last_stamp / user["id"] / "adapter_model.safetensors"
    before_digest = sha256(adapter_path.read_bytes()).hexdigest()
    before = output_for(base, tokenizer, device, final_task)["response"]
    delete(external, "current-day")
    remaining = inspect(external)
    after = output_for(base, tokenizer, device, final_task)["response"]
    after_digest = sha256(adapter_path.read_bytes()).hexdigest()
    deletion = {
        "deleted_record": "current-day", "record_still_present": any(row["id"] == "current-day" for row in remaining),
        "parameter_file_unchanged": before_digest == after_digest, "parametric_response_unchanged": before == after,
        "retrieved_after_deletion": [
            row["id"] for row in UserMemory(remaining).retrieve(final_task["prompt"], day_after(last_stamp), 6)
        ],
    }
    return {
        "experiment": "temporal-replay", "user_id": user["id"], "model": asdict(config), "environment": hardware(device),
        "dataset": dataset["metadata"], "dataset_sha256": digest, "settings": training_settings,
        "period": args.period, "timeline": schedules, "rows": rows, "external_deletion": deletion,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--user", default="user-02")
    parser.add_argument("--period", type=int, default=3)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-t4.json"))
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic-v1.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/lora-sft.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required.")
    config, dataset, settings = ModelConfig.read(args.model), read_json(args.dataset), read_json(args.config)
    user = next(user for user in dataset["users"] if user["id"] == args.user)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = run(args, config, dataset, sha256(args.dataset.read_bytes()).hexdigest(), user, settings, torch.device("cuda:0"))
    record(args.output_dir / "timeline.json", result)


if __name__ == "__main__":
    main()
