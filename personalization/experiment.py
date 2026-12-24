"""Run paired personalization arms and report per-case results."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import torch

from personalization.adapters import open_user_adapter
from personalization.evaluation import aggregate, evaluation_prompt, score_response
from personalization.memory import UserMemory, render_memory
from personalization.model import ModelConfig, chat_input, choice_logits, load_base


ARMS = {
    "A": {"retrieval": False, "adapter": False},
    "B": {"retrieval": True, "adapter": False},
    "C": {"retrieval": False, "adapter": True},
    "D": {"retrieval": True, "adapter": True},
    "W": {"retrieval": False, "adapter": True},
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def record(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def hardware(device: torch.device) -> dict:
    properties = torch.cuda.get_device_properties(device)
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "accelerate": version("accelerate"),
        "cuda": torch.version.cuda,
        "gpu": properties.name,
        "gpu_total_bytes": properties.total_memory,
    }


@torch.inference_mode()
def generate(model, tokenizer, device: torch.device, prompt: str, max_new_tokens: int, *,
             measure_cuda: bool = False, assistant_prefix: str = "", stop_strings: tuple[str, ...] = (),
             temperature: float | None = None) -> dict:
    started = perf_counter()
    inputs = chat_input(tokenizer, prompt, device)
    if assistant_prefix:
        prefix = tokenizer(assistant_prefix, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        inputs["input_ids"] = torch.cat((inputs["input_ids"], prefix), dim=-1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    input_tokens = inputs["input_ids"].shape[-1]
    context_window = model.config.max_position_embeddings
    if input_tokens + max_new_tokens > context_window:
        raise ValueError(f"The query and generation budget exceed the {context_window}-token context window.")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    generation_started = perf_counter()
    if measure_cuda:
        cuda_start, cuda_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        cuda_start.record()
    stopping = {"stop_strings": list(stop_strings), "tokenizer": tokenizer} if stop_strings else {}
    decoding = {"temperature": temperature, "top_p": 0.9} if temperature is not None else {}
    result = model.generate(**inputs, do_sample=temperature is not None, max_new_tokens=max_new_tokens,
                            **stopping, **decoding)
    if measure_cuda:
        cuda_end.record()
    torch.cuda.synchronize(device)
    generation_seconds = perf_counter() - generation_started
    generated = result[0, input_tokens:]
    return {
        "response": (assistant_prefix + tokenizer.decode(generated, skip_special_tokens=True)).strip(),
        "input_tokens": input_tokens,
        "generated_tokens": generated.numel(),
        "context_window_tokens": context_window,
        "generation_seconds": generation_seconds,
        "inference_seconds": perf_counter() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        **({"generation_cuda_seconds": cuda_start.elapsed_time(cuda_end) / 1_000} if measure_cuda else {}),
    }


@torch.inference_mode()
def score_choices(model, tokenizer, device, prompt: str, task: dict) -> dict:
    options = task["options"]
    if not options:
        return {}
    logits = dict(zip(options, choice_logits(model, tokenizer, device, prompt, options).tolist(), strict=True))
    expected = task["answer"]
    ranked = max(logits, key=logits.__getitem__)
    return {
        "choice_logits": logits,
        "constrained_choice": ranked,
        "constrained_correct": ranked == expected,
        "correct_choice_margin": logits[expected] - max(score for label, score in logits.items() if label != expected),
    }


def run(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run on a Colab GPU or another CUDA machine.")
    device = torch.device("cuda:0")
    config = ModelConfig.read(args.model)
    settings = read_json(args.config)
    dataset = read_json(args.dataset)
    dataset_digest = sha256(args.dataset.read_bytes()).hexdigest()
    if any(ARMS[arm]["adapter"] for arm in args.arms) and args.adapters is None:
        raise ValueError("Supply --adapters to run parametric or hybrid evaluation.")
    users = [user for user in dataset["users"] if not args.users or user["id"] in args.users]
    if not users or args.users and {user["id"] for user in users} != set(args.users):
        raise ValueError("Select valid user IDs from the dataset.")
    if any(args.tasks and not set(args.tasks) <= {task["id"] for task in user[args.split]} for user in users):
        raise ValueError("Selected task IDs must be present in the requested split.")
    model, tokenizer = load_base(config, device)
    generate(model, tokenizer, device, "Reply with OK.", 4)
    profile_ids = [user["id"] for user in dataset["users"]]
    successor = dict(zip(profile_ids, profile_ids[1:] + profile_ids[:1], strict=True))
    adapter_records = {}
    rows = []
    memories = {user["id"]: UserMemory(user["training"]) for user in users}
    cases = [
        (arm, user["id"], task)
        for arm in sorted(args.arms, key=lambda arm: ARMS[arm]["adapter"])
        for user in users
        for task in user[args.split]
        if not args.tasks or task["id"] in args.tasks
    ]
    for arm, user_id, task in cases:
        selected = None
        activation_seconds = 0.0
        if ARMS[arm]["adapter"]:
            selected = successor[user_id] if arm == "W" else user_id
            started = perf_counter()
            model, metadata = open_user_adapter(model, args.adapters, config, selected)
            torch.cuda.synchronize(device)
            activation_seconds = perf_counter() - started
            if metadata["dataset_sha256"] != dataset_digest:
                raise ValueError(f"The adapter for {selected} was trained with different dataset bytes.")
            adapter_records[selected] = metadata
        started = perf_counter()
        retrieved = memories[user_id].retrieve(task["prompt"], task["date"], settings["retrieval_limit"]) if ARMS[arm]["retrieval"] else []
        prompt = evaluation_prompt(task, render_memory(retrieved))
        preparation_seconds = perf_counter() - started
        result = generate(model, tokenizer, device, prompt, settings["max_new_tokens"])
        started = perf_counter()
        choices = score_choices(model, tokenizer, device, prompt, task)
        rows.append({
            "arm": arm,
            "user_id": user_id,
            "task_id": task["id"],
            "domain": task["domain"],
            "retrieved_ids": [item["id"] for item in retrieved],
            "adapter_user_id": selected,
            "adapter_activation_seconds": activation_seconds,
            "prompt_preparation_seconds": preparation_seconds,
            "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
            **result,
            **choices,
            "choice_scoring_seconds": perf_counter() - started if choices else None,
            **score_response(task, result["response"]),
        })
        if len(rows) % 10 == 0:
            print(f"Completed {len(rows)}/{len(cases)} evaluations", flush=True)
    return {
        "experiment": "paired-personalization",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": asdict(config),
        "environment": hardware(device),
        "dataset": dataset["metadata"],
        "dataset_sha256": dataset_digest,
        "split": args.split,
        "settings": settings,
        "user_ids": [user["id"] for user in users],
        "adapter_training": adapter_records,
        "metrics": {arm: aggregate([row for row in rows if row["arm"] == arm]) for arm in args.arms},
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-t4.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic-v1.json"))
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--arms", nargs="+", choices=sorted(ARMS), default=["A", "B"])
    parser.add_argument("--adapters", type=Path)
    parser.add_argument("--users", nargs="+")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args)
    except torch.cuda.OutOfMemoryError as error:
        parser.exit(1, f"CUDA out of memory. Restart the runtime or reduce the generation budget: {error}\n")
    record(args.output, result)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
