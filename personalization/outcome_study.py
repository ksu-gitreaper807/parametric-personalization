"""Train outcome-supervised write gates and evaluate literal LoRA writes."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

from safetensors.torch import save_file
import torch

from personalization.adapters import frozen_snapshot
from personalization.evaluation import parse_response
from personalization.experiment import generate, hardware, read_json, record
from personalization.hypernetwork import load_generated, projection_layout, use_generated_adapter
from personalization.literal_writer import fit_writer, merged_weights
from personalization.memory import UserMemory, render_memory
from personalization.model import ModelConfig, load_base
from personalization.outcome_checks import check_action, write_utility
from personalization.outcome_gate import calibrate_gate, episode_for, fit_gate
from personalization.outcome_tasks import CUTOFF, EVAL_QUERIES, REPOS, TRAIN_REPOS, VALIDATION_REPOS, action_prompt, events, test_cohort


GATE_MODES = ("outcome-bce", "outcome-infonce")
ADAPTER_MODES = ("all-writes", *GATE_MODES, "oracle-write")


def labels_for(repo) -> dict:
    return {item.key: asdict(write_utility(repo, item)) for item in events(repo)}


def quality_of_selection(selected: list[str], labels: dict) -> dict:
    useful = {key for key, outcome in labels.items() if outcome["ok"]}
    return {"selected": selected, "useful": sorted(useful),
            "selected_useful": len(useful.intersection(selected)),
            "selected_failed": sum(not labels[key]["ok"] for key in selected)}


def fit_gates(settings: dict, output: Path) -> tuple[dict, dict, float]:
    start = perf_counter()
    episodes = [episode_for(repo, settings["gate_width"]) for repo in TRAIN_REPOS]
    if settings.get("augment_gate"):
        episodes.extend(episode_for(repo, settings["gate_width"], paraphrase=True) for repo in TRAIN_REPOS)
    calibration = [episode_for(repo, settings["gate_width"]) for repo in VALIDATION_REPOS] if settings.get("calibrate_gate") else []
    label_seconds = perf_counter() - start
    gates, training = {}, {}
    validation = {repo.key: labels_for(repo) for repo in VALIDATION_REPOS}
    for mode in GATE_MODES:
        gate, trace = fit_gate(episodes, settings, mode == "outcome-infonce")
        if calibration:
            started = perf_counter()
            calibrate_gate(gate, calibration)
            trace["calibration_seconds"] = perf_counter() - started
        trace["threshold"] = gate.threshold
        trace["episodes"] = len(episodes)
        gates[mode] = gate
        save_file(gate.state_dict(), output / f"{mode}.safetensors")
        trace["validation"] = {
            repo.key: quality_of_selection(gate.select(repo), validation[repo.key]) for repo in VALIDATION_REPOS
        }
        training[mode] = trace
        print(mode, trace["validation"], flush=True)
    return gates, training, label_seconds


def prepare_adapters(model, tokenizer, layout, settings, device, dtype, gates, repo, output):
    history = events(repo)
    by_id = {item.key: item for item in history}
    labels = labels_for(repo)
    choices = {
        "all-writes": [item.key for item in history if item.action is not None],
        **{mode: gate.select(repo) for mode, gate in gates.items()},
        "oracle-write": [item.key for item in history if labels[item.key]["ok"]],
    }
    cache, adapters, ledger = {}, {}, {}
    for mode in ADAPTER_MODES:
        selected = tuple(sorted(choices[mode]))
        reused = selected in cache
        if not reused:
            tag = sha256(json.dumps(selected).encode()).hexdigest()[:12]
            path = output / repo.key / tag / "adapter.safetensors"
            trace = fit_writer(model, tokenizer, layout, device, dtype, [by_id[key] for key in selected], settings, path)
            factors = {
                name: (down.to(dtype), up.to(dtype))
                for name, (down, up) in load_generated(path, layout, settings["writer_rank"], device).items()
            }
            cache[selected] = (path, trace, factors)
        path, trace, factors = cache[selected]
        adapters[mode] = factors
        ledger[mode] = {
            **quality_of_selection(list(selected), labels), **trace,
            "artifact": str(path.relative_to(output)), "reused_in_trial": reused,
        }
        print(repo.key, mode, ledger[mode], flush=True)
    return adapters, ledger, labels


def evaluate_repo(model, tokenizer, settings, device, repo, adapters, rng) -> list[dict]:
    rows = []
    memory = UserMemory([item.observation() for item in events(repo)])
    scale = settings["writer_alpha"] / settings["writer_rank"]
    for task, question in EVAL_QUERIES.items():
        modes = ["frozen", "retrieval", *ADAPTER_MODES]
        rng.shuffle(modes)
        for mode in modes:
            context = use_generated_adapter(model, adapters[mode], scale) if mode in adapters else nullcontext()
            rows.append(evaluate_action(model, tokenizer, settings, device, repo, memory, task, question, mode, context))
    return rows


def evaluate_action(model, tokenizer, settings, device, repo, memory, task, question, mode, context) -> dict:
    start = perf_counter()
    evidence = memory.retrieve(question, CUTOFF, 6) if mode == "retrieval" else []
    prompt = action_prompt(question, render_memory(evidence))
    with context:
        generation = generate(model, tokenizer, device, prompt, settings["max_new_tokens"], measure_cuda=True)
    elapsed = perf_counter() - start
    answer = parse_response(generation["response"]).get("answer")
    proposed = answer.strip() if isinstance(answer, str) else None
    result = check_action(repo, task, proposed)
    return {
        "repo": repo.key, "task": task, "arm": mode, "answer": proposed, "result": asdict(result),
        "prompt_sha256": sha256(prompt.encode()).hexdigest(),
        "retrieved_ids": [row["id"] for row in evidence],
        "request_seconds": elapsed, **generation,
    }


def evaluate_merged_repo(model, tokenizer, settings, device, repo, adapters, ledger, rng) -> list[dict]:
    rows = []
    memory = UserMemory([item.observation() for item in events(repo)])
    scale = settings["writer_alpha"] / settings["writer_rank"]
    modes = ["frozen", "retrieval", *ADAPTER_MODES]
    rng.shuffle(modes)
    for mode in modes:
        context = merged_weights(model, adapters[mode], scale) if mode in adapters else nullcontext()
        started = perf_counter()
        with context:
            if mode in ledger:
                torch.cuda.synchronize(device)
                ledger[mode]["merge_seconds"] = perf_counter() - started
            for task, question in EVAL_QUERIES.items():
                rows.append(evaluate_action(model, tokenizer, settings, device, repo, memory, task, question, mode, nullcontext()))
    return rows


def run(model_config, settings, output: Path) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("The direct-write experiment requires CUDA.")
    if settings["gate_epochs"] < 1 or settings["writer_steps"] < 1 or settings["write_budget"] < 1:
        raise ValueError("Gate epochs, writer steps, and write budget must be positive.")
    gates, training, label_seconds = fit_gates(settings, output)
    device = torch.device("cuda:0")
    dtype = getattr(torch, model_config.dtype)
    model, tokenizer = load_base(model_config, device)
    original = frozen_snapshot(model)
    layout = projection_layout(model, settings["target_modules"])
    generate(model, tokenizer, device, 'Reply with {"answer":"OK"}.', 4)
    rng = random.Random(settings["seed"])
    rows, writers, outcomes = [], {}, {}
    test_repos = test_cohort(settings)
    for repo in test_repos:
        adapters, writers[repo.key], outcomes[repo.key] = prepare_adapters(
            model, tokenizer, layout, settings, device, dtype, gates, repo, output,
        )
        if settings.get("merge_serving"):
            rows.extend(evaluate_merged_repo(model, tokenizer, settings, device, repo, adapters, writers[repo.key], rng))
        else:
            rows.extend(evaluate_repo(model, tokenizer, settings, device, repo, adapters, rng))
        print(f"Completed {repo.key}, {len(rows)} verified proposals", flush=True)
    final = frozen_snapshot(model)
    if final != original:
        raise RuntimeError("The base checkpoint changed.")
    corpus_repos = REPOS if settings.get("cohort") != "fresh" else (*TRAIN_REPOS, *VALIDATION_REPOS, *test_repos)
    corpus = [{"repo": asdict(repo), "events": [asdict(item) for item in events(repo)]} for repo in corpus_repos]
    return {
        "experiment": "execution-outcome-literal-write-v1",
        "model": asdict(model_config), "environment": hardware(device), "settings": settings,
        "corpus_sha256": sha256(json.dumps(corpus, sort_keys=True).encode()).hexdigest(),
        "train_repos": [repo.key for repo in TRAIN_REPOS],
        "validation_repos": [repo.key for repo in VALIDATION_REPOS],
        "test_repos": [repo.key for repo in test_repos],
        "base_digest_before": original, "base_digest_after": final,
        "gate_label_creation_seconds": label_seconds, "gate_training": training,
        "writers": writers, "test_event_outcomes": outcomes, "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-t4.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/outcome-write.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = run(ModelConfig.read(args.model), read_json(args.config), args.output_dir)
    record(args.output_dir / "result.json", result)


if __name__ == "__main__":
    main()
