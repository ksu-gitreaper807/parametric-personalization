"""Train and evaluate selectively written adapters on coding-agent episodes."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

from safetensors.torch import load_file, save_file
import torch

from personalization.adapters import frozen_snapshot
from personalization.agent_write_tasks import CUTOFF, REPOSITORIES, history_for, tasks_for_repo
from personalization.context import embed_record
from personalization.evaluation import evaluation_prompt, score_response
from personalization.experiment import generate, hardware, read_json, record
from personalization.hypernetwork import projection_layout, save_generated, use_generated_adapter
from personalization.memory import UserMemory, render_memory
from personalization.model import ModelConfig, load_base
from personalization.supervision import response
from personalization.train import completion_batch
from personalization.write_policy import SelectiveAdapter, WriteHistory, encode_write_history


MODES = ("all-records", "learned-write", "learned-write-infonce")


@dataclass(frozen=True)
class Episode:
    history: WriteHistory
    batch: dict[str, torch.Tensor]
    query: torch.Tensor
    candidates: torch.Tensor


def coding_split(settings: dict) -> tuple:
    repos = {repo.id: repo for repo in REPOSITORIES}
    train_ids, test_ids = (settings[key] for key in ("meta_train_repos", "meta_test_repos"))
    if (
        not train_ids or not test_ids or len(set(train_ids + test_ids)) != len(train_ids + test_ids)
        or set(train_ids + test_ids) != repos.keys()
    ):
        raise ValueError("The train and test repository lists must partition the repository catalog.")
    return [repos[key] for key in train_ids], [repos[key] for key in test_ids]


def embed_contrasts(task: dict, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    answer_labels = [task["answer"], *task["negative_answers"]]
    semantic_answers = [task["options"].get(label, label) for label in answer_labels]
    query = embed_record(task["prompt"], width).to(device)
    candidates = torch.stack([embed_record(item, width) for item in semantic_answers]).to(device)
    return query, candidates


def training_episodes(repos, tokenizer, settings, device) -> list[Episode]:
    episodes = []
    for repo in repos:
        history = encode_write_history(history_for(repo), CUTOFF, settings["width"]).to(device)
        for task in tasks_for_repo(repo):
            target = response(task["answer"], task["rationale"], [], [])
            batch = completion_batch(tokenizer, device, evaluation_prompt(task), target, settings["max_sequence_tokens"])
            query, candidates = embed_contrasts(task, settings["width"], device)
            episodes.append(Episode(history, batch, query, candidates))
    return episodes


def train_policy(model, adapter, episodes, settings, model_config, device, mode: str) -> dict:
    all_records = mode == "all-records"
    auxiliary_weight = settings["infonce_weight"] if mode == "learned-write-infonce" else 0.0
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=settings["learning_rate"], weight_decay=0)
    precision = getattr(torch, model_config.dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16)
    rng = random.Random(settings["seed"])
    episodes = list(episodes)
    trace = []
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    for epoch in range(settings["epochs"]):
        rng.shuffle(episodes)
        totals = {"answer_loss": 0.0, "write_cost": 0.0, "infonce_loss": 0.0, "selected_records": 0.0}
        for episode in episodes:
            optimizer.zero_grad(set_to_none=True)
            decision = adapter(episode.history, write_all=all_records)
            with use_generated_adapter(model, decision.factors, adapter.scale), torch.autocast(
                "cuda", dtype=precision, enabled=precision != torch.float32,
            ):
                answer_loss = model(**episode.batch, use_cache=False).loss
            if auxiliary_weight:
                auxiliary = adapter.future_loss(decision.summary, episode.query, episode.candidates)
            else:
                auxiliary = answer_loss.new_zeros(())
            loss = answer_loss + settings["write_cost"] * decision.write_cost + auxiliary_weight * auxiliary
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {mode}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            totals["answer_loss"] += answer_loss.detach().item()
            totals["write_cost"] += decision.write_cost.detach().item()
            totals["infonce_loss"] += auxiliary.detach().item()
            totals["selected_records"] += decision.selected.sum().item()
        step = {"epoch": epoch + 1, **{name: total / len(episodes) for name, total in totals.items()}}
        trace.append(step)
        print(mode, step, flush=True)
    torch.cuda.synchronize(device)
    return {
        "training_seconds": perf_counter() - started,
        "training_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "infonce_weight": auxiliary_weight,
        "trace": trace,
    }


@torch.inference_mode()
def prepare_repo(repo, adapters, settings, device, output: Path) -> tuple:
    history = history_for(repo)
    started = perf_counter()
    encoded = encode_write_history(history, CUTOFF, settings["width"]).to(device)
    torch.cuda.synchronize(device)
    encode_seconds = perf_counter() - started
    decisions, costs = {}, {}
    for mode, adapter in adapters.items():
        started = perf_counter()
        decision = adapter(encoded, write_all=mode == "all-records")
        torch.cuda.synchronize(device)
        generation_seconds = perf_counter() - started
        path = output / mode / repo.id / "adapter.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_generated(path, decision.factors)
        chosen = [key for key, selected in zip(encoded.ids, decision.selected.tolist(), strict=True) if selected]
        costs[mode] = {
            "written_records": chosen,
            "skipped_records": [key for key in encoded.ids if key not in chosen],
            "encoding_seconds": encode_seconds,
            "adapter_generation_seconds": generation_seconds,
            "adapter_bytes": path.stat().st_size,
        }
        decisions[mode] = decision.factors
    return UserMemory(history), decisions, costs


def evaluate(model, tokenizer, adapters, repos, settings, device, output, max_new_tokens) -> tuple:
    rng = random.Random(settings["seed"])
    generate(model, tokenizer, device, "Reply with OK.", 4)
    rows, writes = [], {}
    for repo in repos:
        memory, factors, writes[repo.id] = prepare_repo(repo, adapters, settings, device, output)
        for task in tasks_for_repo(repo):
            arms = ["frozen", "retrieval", *MODES]
            rng.shuffle(arms)
            for arm in arms:
                started = perf_counter()
                retrieved = memory.retrieve(task["prompt"], task["date"], 6) if arm == "retrieval" else []
                prompt = evaluation_prompt(task, render_memory(retrieved))
                if arm in adapters:
                    with use_generated_adapter(model, factors[arm], adapters[arm].scale):
                        result = generate(model, tokenizer, device, prompt, max_new_tokens, measure_cuda=True)
                else:
                    result = generate(model, tokenizer, device, prompt, max_new_tokens, measure_cuda=True)
                elapsed = perf_counter() - started
                rows.append({
                    "arm": arm, "repo_id": repo.id, "task_id": task["id"],
                    "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
                    "retrieved_ids": [row["id"] for row in retrieved],
                    "request_seconds": elapsed,
                    **result, **score_response(task, result["response"]),
                })
        print(f"Completed {repo.id}: {len(rows)} evaluations", flush=True)
    return rows, writes


def run(model_config, settings, output: Path, max_new_tokens: int) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this benchmark.")
    repos_train, repos_test = coding_split(settings)
    device = torch.device("cuda:0")
    model, tokenizer = load_base(model_config, device)
    layout = projection_layout(model, settings["target_modules"])
    episodes = training_episodes(repos_train, tokenizer, settings, device)
    original = frozen_snapshot(model)
    training, adapters = {}, {}
    for mode in MODES:
        torch.manual_seed(settings["seed"])
        adapter = SelectiveAdapter(layout, settings).to(device)
        training[mode] = train_policy(model, adapter, episodes, settings, model_config, device, mode)
        checkpoint = output / mode / "policy.safetensors"
        checkpoint.parent.mkdir(parents=True, exist_ok=False)
        save_file({name: tensor.cpu() for name, tensor in adapter.state_dict().items()}, checkpoint)
        adapters[mode] = SelectiveAdapter(layout, settings).to(device)
        adapters[mode].load_state_dict(load_file(checkpoint, device=str(device)))
        adapters[mode].eval()
        training[mode]["checkpoint_bytes"] = checkpoint.stat().st_size
    final = frozen_snapshot(model)
    if original != final:
        raise RuntimeError("Selective adapter training changed the frozen base.")
    rows, writes = evaluate(model, tokenizer, adapters, repos_test, settings, device, output, max_new_tokens)
    corpus = [{"repo": asdict(repo), "history": history_for(repo), "tasks": tasks_for_repo(repo)} for repo in REPOSITORIES]
    return {
        "experiment": "coding-agent-selective-write-v1",
        "model": asdict(model_config),
        "settings": settings,
        "environment": hardware(device),
        "corpus_sha256": sha256(json.dumps(corpus, sort_keys=True).encode("utf-8")).hexdigest(),
        "training_examples": len(episodes),
        "base_digest_before": original,
        "base_digest_after": final,
        "max_new_tokens": max_new_tokens,
        "training": training,
        "writes": writes,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-t4.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/write-policy.json"))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = run(ModelConfig.read(args.model), read_json(args.config), args.output_dir, args.max_new_tokens)
    record(args.output_dir / "result.json", result)


if __name__ == "__main__":
    main()
