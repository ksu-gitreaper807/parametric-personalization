"""Interleave retrieval, compact retrieval, and compact hybrid on new questions."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from personalization.adapters import open_user_adapter
from personalization.compact_memory import compact_prompt
from personalization.compact_tasks import FOLLOWUPS, tasks_for
from personalization.evaluation import evaluation_prompt, score_response
from personalization.experiment import generate, hardware, read_json, record
from personalization.memory import UserMemory, render_memory
from personalization.model import ModelConfig, load_base


def run(model_config, settings, source: Path, adapter_root: Path, task_set: str, response_format: str) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the compute comparison.")
    device = torch.device("cuda:0")
    dataset = read_json(source)
    dataset_hash = sha256(source.read_bytes()).hexdigest()
    model, tokenizer = load_base(model_config, device)
    rng = random.Random(settings["seed"])
    rows, adapter_costs, expected = [], {}, {}
    for user in dataset["users"]:
        user_id = user["id"]
        started = perf_counter()
        model, metadata = open_user_adapter(model, adapter_root, model_config, user_id)
        torch.cuda.synchronize(device)
        if metadata["dataset_sha256"] != dataset_hash:
            raise ValueError("The adapter and training history come from different datasets.")
        adapter_costs[user_id] = {
            "activation_seconds": perf_counter() - started,
            "prior_training_loop_seconds": metadata["training_seconds"],
        }
        for context in (model.disable_adapter(), nullcontext()):
            with context:
                generate(model, tokenizer, device, "Reply with OK.", 4)
        memory = UserMemory(user["training"])
        tasks = tasks_for(user, task_set)
        expected[user_id] = tasks
        for task in tasks:
            arms = ["B", "E", "F"]
            rng.shuffle(arms)
            for arm in arms:
                started = perf_counter()
                with model.disable_adapter() if arm != "F" else nullcontext():
                    if arm == "B":
                        retrieved = memory.retrieve(task["prompt"], task["date"], settings["retrieval_limit"])
                        prompt = evaluation_prompt(task, render_memory(retrieved))
                        records = [row["id"] for row in retrieved]
                    else:
                        prompt, records = compact_prompt(task, memory, settings["retrieval_limit"], response_format)
                    result = generate(model, tokenizer, device, prompt, settings["max_new_tokens"], measure_cuda=True)
                elapsed = perf_counter() - started
                rows.append({
                    "arm": arm,
                    "user_id": user_id,
                    "task_id": task["id"],
                    "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
                    "retrieved_ids": records,
                    "request_seconds": elapsed,
                    **result,
                    **score_response(task, result["response"]),
                })
        print(f"Completed {user_id}, {len(rows)} rows", flush=True)
    heldout = json.dumps(expected, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {
        "experiment": f"compact-joint-{task_set}-v1",
        "task_set": task_set,
        "response_format": response_format,
        "model": asdict(model_config),
        "environment": hardware(device),
        "dataset_sha256": dataset_hash,
        "heldout_sha256": sha256(heldout).hexdigest(),
        "settings": settings,
        "adapter_costs": adapter_costs,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-t4.json"))
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic-v1.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--adapters", type=Path, default=Path("runs/sft-v1"))
    parser.add_argument("--task-set", choices=sorted(FOLLOWUPS), default="october")
    parser.add_argument("--response-format", choices=("concise", "shared"), default="concise")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run(ModelConfig.read(args.model), read_json(args.config), args.dataset, args.adapters,
                 args.task_set, args.response_format)
    record(args.output, result)


if __name__ == "__main__":
    main()
