"""Replay the selective-write application benchmark and compare quality and cost."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from personalization.harbor_checks import assess
from personalization.harbor_followup_checks import assess_fresh
from personalization.harbor_memory import ARMS, PLAYBOOK, feature_prompt, history, repair_prompt
from personalization.harbor_patches import InvalidPatch, validate_patch
from personalization.harbor_public import probe
from personalization.harbor_results import paired_counts, require
from personalization.harbor_tasks import PHASES


def verify_training(data: dict) -> None:
    require(data["base_before"] == data["base_after"], "The backbone changed.")
    train, settings = data["training"], data["settings"]
    require(train["before"] != train["after"] and train["bytes"] > 0, "LoRA weight update missing.")
    require(len(train["losses"]) == settings["write_steps"] and all(map(isfinite, train["losses"])),
            "Adapter training trace incomplete.")
    records = history()
    for details in data["gate"]["policies"].values():
        scores = details["scores"]
        require(scores.keys() == {item.key for item in records}, "Incomplete write-gate scores.")
        winners = [max((item.key for item in records if item.module == module), key=scores.__getitem__)
                   for module in dict.fromkeys(item.module for item in records)]
        selection = [key for key in winners if scores[key] >= details["threshold"]]
        require(selection == details["selected"], "Recorded write selection differs from its gate scores.")
    chosen = set(data["gate"]["policies"]["infonce"]["selected"])
    require(train["examples"] == sum(1 + 2 * len(item.exercises) for item in records if item.key in chosen),
            "Recorded training set size differs from the selected lessons.")


def replay_attempt(row: dict, prompt: str, feature, sources: dict) -> str | None:
    require(row["prompt_sha256"] == sha256(prompt.encode()).hexdigest(), "Recorded prompt differs from protocol.")
    try:
        patch = validate_patch(feature, row["response"])
    except InvalidPatch as error:
        patch, feedback = None, str(error)
    else:
        feedback = probe({**sources, feature.name: patch}, feature.name)
    require(patch == row["patch"] and feedback == row["feedback"], "Public repair decision did not replay.")
    return patch


def replay_releases(data: dict) -> dict:
    rows = {(row["arm"], row["feature"]): row for row in data["rows"]}
    wanted = {(arm, feature.name) for arm in ARMS for features in PHASES for feature in features}
    require(len(rows) == len(data["rows"]) and rows.keys() == wanted, "Missing or repeated attempt.")
    retrieved = {item.module: item for item in PLAYBOOK}
    releases = {arm: {} for arm in ARMS}
    for phase, features in enumerate(PHASES, start=1):
        for feature in features:
            short = set()
            for arm in ARMS:
                lesson = retrieved[feature.module] if arm == "retrieval" else None
                prompt, row = feature_prompt(feature, lesson), rows[arm, feature.name]
                require((row["phase"], row["module"], row["initial_prompt"], row["retrieved"]) == (
                    phase, feature.module, prompt, lesson.key if lesson else None,
                ), f"Prompt, phase or retrieval mismatch for {arm} {feature.name}.")
                attempts, sources = row["attempts"], releases[arm]
                first = attempts[0]
                require(len(attempts) == 1 + bool(first["feedback"]), "Unequal repair policy.")
                selected = replay_attempt(first, prompt, feature, sources)
                if len(attempts) == 2:
                    second = attempts[1]
                    replacement = replay_attempt(second, repair_prompt(prompt, first["response"], first["feedback"]),
                                                 feature, sources)
                    if replacement and (not selected or not second["feedback"]):
                        selected = replacement
                require(selected == row["selected_patch"], "Selected patch did not replay.")
                if selected:
                    sources[feature.name] = selected
                if lesson is None:
                    short.add(first["input_tokens"])
            require(len(short) == 1, f"The short arms used different initial token counts for {feature.name}.")
    require(releases == data["release"], "The reported release is different from the replayed patch selection.")
    return releases


def audit(data: dict) -> dict:
    verify_training(data)
    releases = replay_releases(data)
    merge_keys = Counter((row["arm"], row["phase"]) for row in data["merges"])
    require(merge_keys == Counter((arm, phase) for arm in ARMS for phase in range(1, len(PHASES) + 1)),
            "Incomplete serving setup accounting.")
    summary = {}
    for arm in ARMS:
        scores = assess(releases[arm])
        require(scores == data["evaluation"][arm], f"Private holdout results did not replay for {arm}.")
        fresh = assess_fresh(releases[arm])
        trajectories = assess_fresh(releases[arm], trajectories=True)
        confirmation = assess_fresh(releases[arm], confirmation=True)
        rows = [row for row in data["rows"] if row["arm"] == arm]
        responses = [response for row in rows for response in row["attempts"]]
        measurements = {key: sum(response[key] for response in responses) for key in (
            "input_tokens", "generated_tokens", "inference_seconds", "generation_cuda_seconds", "check_seconds",
        )}
        units = scores["unit"]
        summary[arm] = {"accepted_patches": len(releases[arm]), "unit_passes": sum(map(sum, units.values())),
                        "complete_features": sum(map(all, units.values())),
                        "integration_passes": sum(scores["integration"].values()),
                        "integration": scores["integration"], "fresh_passes": sum(fresh.values()), "fresh": fresh,
                        "trajectory_passes": sum(trajectories.values()), "trajectories": trajectories,
                        "confirmation_passes": sum(confirmation.values()), "confirmation": confirmation,
                        "repairs": len(responses) - len(rows),
                        "initial_input_tokens": sum(row["attempts"][0]["input_tokens"] for row in rows),
                        "max_input_tokens": max(response["input_tokens"] for response in responses),
                        "peak_allocated_bytes": max(response["peak_allocated_bytes"] for response in responses),
                        "merge_seconds": sum(row["seconds"] for row in data["merges"] if row["arm"] == arm),
                        **measurements}
        summary[arm]["serving_seconds"] = sum(summary[arm][key] for key in (
            "inference_seconds", "check_seconds", "merge_seconds",
        ))
    selected, retrieval, frozen = (summary[arm] for arm in ("selective-short", "retrieval", "frozen-short"))
    comparisons = {
        "less_context_than_retrieval": selected["input_tokens"] < retrieval["input_tokens"],
        "serves_faster_than_retrieval": selected["serving_seconds"] < retrieval["serving_seconds"],
        "unit_quality_vs_retrieval": selected["unit_passes"] - retrieval["unit_passes"],
        "unit_quality_vs_frozen_short": selected["unit_passes"] - frozen["unit_passes"],
        "lost_retrieval_scenarios": [case for group in ("integration", "fresh", "trajectories", "confirmation")
                                     for case, ok in retrieval[group].items()
                                     if ok and not selected[group][case]],
        "added_retrieval_scenarios": [case for group in ("integration", "fresh", "trajectories", "confirmation")
                                      for case, ok in selected[group].items()
                                      if ok and not retrieval[group][case]],
        "paired_features_vs_retrieval": paired_counts(data["evaluation"]["selective-short"]["unit"],
                                                       data["evaluation"]["retrieval"]["unit"]),
        "paired_features_vs_frozen_short": paired_counts(data["evaluation"]["selective-short"]["unit"],
                                                          data["evaluation"]["frozen-short"]["unit"]),
    }
    return {"arms": summary, "comparisons": comparisons}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.result.read_text(encoding="utf-8"))), indent=2))


if __name__ == "__main__":
    main()
