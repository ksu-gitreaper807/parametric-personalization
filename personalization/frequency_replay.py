"""Serve saved sweep policies on the same application without retraining."""

import argparse
from pathlib import Path
import random

import torch

from personalization.adapters import frozen_snapshot
from personalization.experiment import read_json, record
from personalization.frequency_app import cases_for, deduplicated_memory, test_cohort
from personalization.frequency_metrics import Arm, classification
from personalization.frequency_model import Component, letter_token_ids
from personalization.frequency_study import evaluate_arm
from personalization.hypernetwork import load_generated, projection_layout
from personalization.model import ModelConfig, load_base


def replay(folder: Path, repo_key: str, requested: list[str] | None) -> dict:
    run = read_json(folder / "result.json")
    settings = run["settings"]
    repo = next((entry for entry in test_cohort(settings) if entry.key == repo_key), None)
    if repo is None:
        raise ValueError("Choose a test repository from the saved run.")
    arms = {entry["name"]: Arm(**entry) for entry in run["heldout_arms"]}
    names = requested or list(arms)
    if not set(names) <= arms.keys() or len(names) != len(set(names)):
        raise ValueError("Choose unique arms present in the saved run.")
    if not torch.cuda.is_available():
        raise RuntimeError("The replay requires a CUDA device.")
    device = torch.device("cuda:0")
    model, tokenizer = load_base(ModelConfig(**run["model"]), device)
    before = frozen_snapshot(model)
    if before != run["before"]:
        raise ValueError("The frozen base hash differs from the recorded benchmark.")
    layout = projection_layout(model, settings["target_modules"])
    letters = letter_token_ids(tokenizer, device)
    scale = settings["alpha"] / settings["rank"]
    components = []
    for concept, trace in run["test"]["training"][repo.key].items():
        path = (folder / trace["artifact"]).resolve()
        if not path.is_relative_to(folder.resolve()) or path.stat().st_size != trace["bytes"]:
            raise ValueError(f"Invalid component artifact for {repo.key}:{concept}.")
        factors = load_generated(path, layout, settings["rank"], device)
        components.append(Component(concept, trace["count"], scale, factors))
    expected = {
        (row["arm"], row["concept"], row["variant"]): row["predicted_index"]
        for row in run["test"]["rows"] if row["repo"] == repo.key
    }
    memory = deduplicated_memory(repo)
    cases = cases_for(repo)
    names = list(names)
    random.Random(settings["seed"]).shuffle(names)
    results = {}
    for name in names:
        rows, merge = evaluate_arm(model, tokenizer, device, letters, cases, components, settings, arms[name], memory)
        matches = sum(row["predicted_index"] == expected[name, row["concept"], row["variant"]] for row in rows)
        results[name] = {
            "same_decisions_as_benchmark": matches, "cases": len(rows), "merge_seconds": merge,
            "metrics": classification(rows), "rows": rows,
        }
    if frozen_snapshot(model) != before:
        raise RuntimeError("Replay changed the frozen checkpoint.")
    return {"repository": repo.key, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--arm", action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.run, args.repo, args.arm)
    record(args.output, result)
    for arm, summary in result["results"].items():
        print(f"{arm}: {summary['same_decisions_as_benchmark']}/{summary['cases']} choices reproduced", flush=True)


if __name__ == "__main__":
    main()
