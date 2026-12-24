"""Train frequency-weighted LoRA and sweep retrieval, strength, and routing."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter

from safetensors.torch import load_file
import torch

from personalization.adapters import frozen_snapshot
from personalization.experiment import hardware, read_json, record
from personalization.frequency_app import (
    CUTOFF, DEV_REPOS, action_menu_prompt, cases_for, deduplicated_memory, distinct_history,
    frequency_weight, full_history, mention_count, reference_action, seed_from, test_cohort,
)
from personalization.frequency_metrics import Arm, grid, select_arms
from personalization.frequency_model import compose, decide, letter_token_ids, train_component
from personalization.hypernetwork import projection_layout
from personalization.literal_writer import merged_weights
from personalization.memory import UserMemory, render_memory
from personalization.model import ModelConfig, load_base
from personalization.outcome_checks import check_action
from personalization.outcome_gate import OutcomeGate


def load_gate(folder: Path) -> tuple[OutcomeGate, dict]:
    manifest = read_json(folder / "result.json")
    path = folder / "outcome-bce.safetensors"
    gate = OutcomeGate(manifest["settings"])
    gate.load_state_dict(load_file(path))
    gate.threshold = manifest["gate_training"]["outcome-bce"]["threshold"]
    return gate.eval(), {"checkpoint_sha256": sha256(path.read_bytes()).hexdigest(), "threshold": gate.threshold}


def prepare_components(model, tokenizer, layout, device, dtype, letters, repo, gate, settings, output):
    chosen = set(gate.select(repo))
    history = full_history(repo)
    components, trace = [], {}
    for event in distinct_history(repo):
        if event.key not in chosen or event.action_type is None:
            continue
        count = mention_count(event, history)
        if not count:
            continue
        if event.action_type in trace:
            raise ValueError(f"The gate selected conflicting actions for {repo.key}:{event.action_type}.")
        path = output / repo.key / event.action_type / "adapter.safetensors"
        component, notes = train_component(model, tokenizer, layout, device, dtype, letters, repo,
                                           event, count, settings, path)
        trace[component.concept] = {**notes, "artifact": str(path.relative_to(output))}
        components.append(component)
    return components, trace


def decide_case(model, tokenizer, device, letters, case, arm: Arm, memory: UserMemory, budget: int) -> dict:
    start = perf_counter()
    notes = memory.retrieve(case.query, CUTOFF, budget) if budget else []
    evidence = render_memory(notes)
    timing = decide(model, tokenizer, device, letters, case, evidence, request_start=start)
    predicted = max(range(len(case.choices)), key=timing["scores"].__getitem__)
    expected = next(index for index, item in enumerate(case.choices) if item.value == reference_action(case.repo, case.concept))
    choice = case.choices[predicted]
    outcome = check_action(case.repo, case.concept, choice.value)
    return {
        "repo": case.repo.key, "concept": case.concept, "variant": case.variant, "arm": arm.name,
        "expected_role": case.choices[expected].role, "predicted_role": choice.role, "action": choice.value,
        "expected_index": expected, "predicted_index": predicted, "verified": outcome.ok, "fixture": asdict(outcome),
        "expected_margin": timing["scores"][expected] - max(score for index, score in enumerate(timing["scores"])
                                                            if index != expected),
        "prompt_sha256": sha256(action_menu_prompt(case, evidence).encode()).hexdigest(),
        "retrieved_ids": [note["id"] for note in notes], **timing,
    }


def scoped_groups(cases, components, arm: Arm) -> list[tuple]:
    if arm.route == "joint" or not arm.strength:
        return [(cases, components)]
    return [
        ([case for case in cases if case.concept == concept], [item for item in components if item.concept == concept])
        for concept in dict.fromkeys(case.concept for case in cases)
    ]


def evaluate_arm(model, tokenizer, device, letters, cases, components, settings, arm, memory):
    rows, merge_seconds = [], 0.0
    supported = {item.concept for item in components}
    for group, selected in scoped_groups(cases, components, arm):
        started = perf_counter()
        factors = compose(selected, arm.strength, arm.beta, settings["weight_cap"]) if arm.strength else {}
        context = merged_weights(model, factors, 1.0) if factors else nullcontext()
        with context:
            if factors:
                torch.cuda.synchronize(device)
                merge_seconds += perf_counter() - started
            decide(model, tokenizer, device, letters, group[0])
            rows.extend(
                decide_case(model, tokenizer, device, letters, case, arm, memory,
                            arm.retrieval_budget(case.concept, supported))
                for case in group
            )
    return rows, merge_seconds


def dose_response(model, tokenizer, device, letters, cases, components, settings, arm, memory) -> list[dict]:
    rows = []
    for component in components:
        case = next(case for case in cases if case.concept == component.concept)
        shuffled = list(settings["dose"])
        random.Random(seed_from(case.repo.key, component.concept, settings["seed"])).shuffle(shuffled)
        for count in shuffled:
            experimental = replace(component, count=count)
            single = replace(arm, route="typed", budget=0)
            values, _ = evaluate_arm(model, tokenizer, device, letters, [case], [experimental], settings, single, memory)
            rows.append({**values[0], "count": count,
                         "weight": frequency_weight(count, single.strength, single.beta, settings["weight_cap"])})
    return rows


def cohort(model, tokenizer, layout, device, dtype, letters, repos, gate, settings, arms, output):
    rows, training, merges, doses = [], {}, {}, []
    for repo in repos:
        components, training[repo.key] = prepare_components(
            model, tokenizer, layout, device, dtype, letters, repo, gate, settings, output,
        )
        cases = cases_for(repo)
        memory = deduplicated_memory(repo)
        order = list(arms)
        random.Random(seed_from(repo.key, settings["seed"])).shuffle(order)
        merges[repo.key] = {}
        for arm in order:
            examples, merges[repo.key][arm.name] = evaluate_arm(
                model, tokenizer, device, letters, cases, components, settings, arm, memory,
            )
            rows.extend(examples)
        chosen = next((arm for arm in arms if arm.name == "lora"), None)
        if chosen is not None:
            doses.extend(dose_response(model, tokenizer, device, letters, cases, components, settings, chosen, memory))
        print(f"{repo.key}: {len(components)} components, {len(rows)} matched decisions so far", flush=True)
    return {"rows": rows, "training": training, "merge_seconds": merges, "dose": doses}


def run(model_config, settings, gate_folder: Path, output: Path) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("The inference benchmark requires CUDA.")
    if settings["steps"] < 1 or settings["batch_size"] < 1 or settings["rank"] < 1:
        raise ValueError("Training steps, batch size, and rank must be positive.")
    device = torch.device("cuda:0")
    dtype = getattr(torch, model_config.dtype)
    gate, gate_info = load_gate(gate_folder)
    model, tokenizer = load_base(model_config, device)
    layout = projection_layout(model, settings["target_modules"])
    letters = letter_token_ids(tokenizer, device)
    original = frozen_snapshot(model)
    candidates = grid(settings)
    development = cohort(model, tokenizer, layout, device, dtype, letters, DEV_REPOS, gate, settings, candidates, output)
    serving, tuning = select_arms(candidates, development["rows"])
    record(output / "development.json", {"settings": settings, "tuning": tuning, "development": development})
    print("Development selected", tuning["selected"], flush=True)
    held_out = cohort(model, tokenizer, layout, device, dtype, letters, test_cohort(settings), gate, settings, serving, output)
    after = frozen_snapshot(model)
    if original != after:
        raise RuntimeError("The base weights were not restored after the sweep.")
    return {
        "experiment": "frequency-agent-action-v1", "model": asdict(model_config), "environment": hardware(device),
        "settings": settings, "gate": gate_info, "before": original, "after": after,
        "development_arms": [asdict(arm) for arm in candidates], "heldout_arms": [asdict(arm) for arm in serving],
        "development": development, "tuning": tuning, "test": held_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-t4.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/frequency-sweep.json"))
    parser.add_argument("--gate", type=Path, default=Path("runs/outcome-write-fresh-t4"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = run(ModelConfig.read(args.model), read_json(args.config), args.gate, args.output_dir)
    record(args.output_dir / "result.json", result)


if __name__ == "__main__":
    main()
