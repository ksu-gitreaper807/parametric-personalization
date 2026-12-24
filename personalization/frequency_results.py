"""Audit the matched action sweep and produce F1, confusion, and dose results."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from personalization.frequency_app import (
    CUTOFF, DEV_REPOS, action_menu_prompt, cases_for, deduplicated_memory,
    distinct_history, frequency_weight, full_history, mention_count, reference_action, test_cohort,
)
from personalization.frequency_metrics import Arm, classification, grid, joint_gate, select_arms
from personalization.memory import render_memory
from personalization.outcome_checks import check_action


def verify_row(row: dict, case, memory, budget: int) -> None:
    expected = next(index for index, choice in enumerate(case.choices)
                    if choice.value == reference_action(case.repo, case.concept))
    scores = row["scores"]
    if len(scores) != len(case.choices) or not all(isfinite(score) for score in scores):
        raise ValueError("Invalid option scores.")
    picked = max(range(len(scores)), key=scores.__getitem__)
    choice = case.choices[picked]
    notes = memory.retrieve(case.query, CUTOFF, budget) if budget else []
    prompt = action_menu_prompt(case, render_memory(notes))
    result = check_action(case.repo, case.concept, choice.value)
    margin = scores[expected] - max(score for index, score in enumerate(scores) if index != expected)
    expected_fields = {
        "expected_index": expected, "predicted_index": picked, "expected_role": case.choices[expected].role,
        "predicted_role": choice.role, "action": choice.value, "verified": result.ok, "fixture": asdict(result),
        "retrieved_ids": [note["id"] for note in notes], "prompt_sha256": sha256(prompt.encode()).hexdigest(),
        "expected_margin": margin,
    }
    if any(row[key] != value for key, value in expected_fields.items()):
        raise ValueError(f"Audit disagrees with {row['arm']} for {case.repo.key}:{case.concept}:{case.variant}.")
    if not 0 < row["input_tokens"] <= row["context_window"] or not 0 < row["gpu_seconds"] <= row["request_seconds"]:
        raise ValueError("Invalid request measurements.")


def verify_cohort(data: dict, repos, arms: list[Arm]) -> tuple[dict, dict]:
    configs = {arm.name: arm for arm in arms}
    cases = {(repo.key, case.concept, case.variant): case for repo in repos for case in cases_for(repo)}
    memories = {repo.key: deduplicated_memory(repo) for repo in repos}
    seen = set()
    for row in data["rows"]:
        key = row["repo"], row["concept"], row["variant"]
        identity = key, row["arm"]
        if key not in cases or row["arm"] not in configs or identity in seen:
            raise ValueError("Unmatched or repeated benchmark decision.")
        budget = configs[row["arm"]].retrieval_budget(row["concept"], set(data["training"][row["repo"]]))
        verify_row(row, cases[key], memories[row["repo"]], budget)
        seen.add(identity)
    if len(seen) != len(cases) * len(arms):
        raise ValueError("Incomplete matched cohort.")
    if set(data["training"]) != memories.keys() or set(data["merge_seconds"]) != memories.keys():
        raise ValueError("Incomplete training or setup records.")
    for repo in repos:
        prototypes = {event.key: event for event in distinct_history(repo)}
        history = full_history(repo)
        for concept, trace in data["training"][repo.key].items():
            event = prototypes[trace["record_id"]]
            if event.action_type != concept or trace["count"] != mention_count(event, history):
                raise ValueError("Component frequency differs from its source observations.")
    return cases, memories


def audit(run: dict) -> dict:
    if run["before"] != run["after"]:
        raise ValueError("Frozen base weights changed.")
    candidates = grid(run["settings"])
    if candidates != [Arm(**arm) for arm in run["development_arms"]]:
        raise ValueError("The logged grid differs from the configured grid.")
    verify_cohort(run["development"], DEV_REPOS, candidates)
    chosen, tuning = select_arms(candidates, run["development"]["rows"])
    if chosen != [Arm(**arm) for arm in run["heldout_arms"]] or tuning != run["tuning"]:
        raise ValueError("Held-out configurations were not selected by the development sweep.")
    cases, memories = verify_cohort(run["test"], test_cohort(run["settings"]), chosen)
    lora = next(arm for arm in chosen if arm.name == "lora")
    dose = set()
    for row in run["test"]["dose"]:
        identity = row["repo"], row["concept"], row["count"]
        if row["variant"] != 0 or row["arm"] != "lora" or identity in dose:
            raise ValueError("Invalid dose experiment.")
        if row["weight"] != frequency_weight(row["count"], lora.strength, lora.beta, run["settings"]["weight_cap"]):
            raise ValueError("Recorded dose does not match its weight.")
        verify_row(row, cases[identity[:2] + (0,)], memories[row["repo"]], 0)
        dose.add(identity)
    expected_doses = {
        (repo, concept, count) for repo, training in run["test"]["training"].items() for concept in training
        for count in run["settings"]["dose"]
    }
    if dose != expected_doses:
        raise ValueError("Incomplete counterfactual frequency test.")
    rows = run["test"]["rows"]
    labels = sorted({row[key] for row in rows for key in ("expected_role", "predicted_role")})
    return {arm.name: classification([row for row in rows if row["arm"] == arm.name], labels) for arm in chosen}


def dose_statistics(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["repo"], row["concept"]].append(row)
    by_concept = defaultdict(list)
    monotone = 0
    for (_, concept), items in groups.items():
        margins = [row["expected_margin"] for row in sorted(items, key=lambda row: row["count"])]
        monotone += all(earlier <= later for earlier, later in zip(margins, margins[1:]))
        by_concept[concept].append(margins[-1] - margins[0])
    changes = [value for values in by_concept.values() for value in values]
    return {"components": len(groups), "margin_increased": sum(change > 0 for change in changes),
            "median_margin_change": median(changes) if changes else None, "monotone": monotone,
            "by_concept": {
                concept: (sum(value > 0 for value in values), len(values), median(values))
                for concept, values in sorted(by_concept.items())
            }}


def make_report(run: dict, summaries: dict) -> str:
    rows = run["test"]["rows"]
    request_count = len(rows) // len(summaries)
    lines = [
        "# Frequency-weighted coding-agent sweep", "",
        f"{request_count} held-out actions per arm on {run['environment']['gpu']}. "
        "The same one-forward option selector and fixture execution check serve every arm. "
        "The frozen checkpoint hash is unchanged.", "",
        "| Policy | Macro F1 | Micro F1 | Verified actions | Input tokens | GPU (s) | Request (s) | Median request (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, metrics in summaries.items():
        median_request = median(row["request_seconds"] for row in rows if row["arm"] == arm)
        lines.append(f"| {arm} | {metrics['macro_f1']:.3f} | {metrics['micro_f1']:.3f} | {metrics['verified']}/{request_count} | "
                     f"{metrics['input_tokens']:,} | {metrics['gpu_seconds']:.3f} | {metrics['request_seconds']:.3f} | "
                     f"{1_000 * median_request:.1f} |")
    lines.extend([
        "", "Macro F1 averages actual classes with support. Misfires into other classes still count as false negatives. "
        "Micro F1 is action classification accuracy. Fixture success separately runs the bounded action check.", "",
        "## Held-out comparisons", "",
        "| Candidate | Reference | Better F1 and execution | Faster GPU and requests | Less context |",
        "| --- | --- | --- | --- | --- |",
    ])
    for arm in ("lora", "hybrid"):
        for reference in ("retrieval-full", "retrieval-compact", f"{arm}-flat"):
            result = " | ".join("yes" if value else "no" for value in joint_gate(summaries[arm], summaries[reference]))
            lines.append(f"| {arm} | {reference} | {result} |")
    cases = defaultdict(dict)
    for row in rows:
        cases[row["repo"], row["concept"], row["variant"]][row["arm"]] = row["verified"]
    compact = summaries["retrieval-compact"]
    lines.extend(["", "| Candidate vs compact retrieval | Macro F1 delta | Candidate-only successes | Ties | Reference-only successes |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for arm in ("lora", "hybrid"):
        differences = [int(case[arm]) - int(case["retrieval-compact"]) for case in cases.values()]
        lines.append(f"| {arm} | {summaries[arm]['macro_f1'] - compact['macro_f1']:+.3f} | "
                     f"{differences.count(1)} | {differences.count(0)} | {differences.count(-1)} |")
    lines.extend(["", "## F1 by true role", "", "| Role | Support | " + " | ".join(summaries) + " |",
                  "| --- | ---: |" + " ---: |" * len(summaries)])
    for label, metrics in compact["by_class"].items():
        if metrics["support"]:
            values = " | ".join(f"{summary['by_class'][label]['f1']:.3f}" for summary in summaries.values())
            lines.append(f"| {label} | {metrics['support']} | {values} |")
    lines.extend(["", "## Development sweep", "", f"{len(run['development_arms'])} configurations ranked on three separate repos."])
    for family, arm in run["tuning"]["selected"].items():
        lines.append(f"- {family}: `{arm}`")
    doses = dose_statistics(run["test"]["dose"])
    write_time = sum(item["training_seconds"] for repo in run["test"]["training"].values() for item in repo.values())
    lines.extend([
        "", "## Frequency effect", "",
        f"Holding the prompt, component and competing choices fixed, the highest mention dose raises the correct option's "
        f"margin compared with the lowest dose for {doses['margin_increased']}/{doses['components']} components.",
        "",
        f"Median high-minus-low margin change: {doses['median_margin_change']}. "
        f"All measured doses are nondecreasing for {doses['monotone']}/{doses['components']} components. "
        "The component multiplier is monotone up to its cap. Model scores are measured separately.", "",
        "| Concept | Improved / tested | Median margin change |",
        "| --- | ---: | ---: |",
    ])
    for concept, (improved, total, change) in doses["by_concept"].items():
        lines.append(f"| {concept} | {improved}/{total} | {change:+.3f} |")
    lines.extend([
        "", "## One-time costs", "",
        f"Component training takes {write_time:.2f} "
        "seconds for the test cohort. The table times warmed requests. Merge time is captured separately.",
    ])
    for arm in ("lora", "hybrid"):
        total = sum(modes[arm] for modes in run["test"]["merge_seconds"].values())
        saving = compact["request_seconds"] - summaries[arm]["request_seconds"]
        payback = f"about {ceil(request_count * (total + write_time) / saving):,} matched requests" if saving > 0 else "unavailable at the measured serving rate"
        lines.append(f"- {arm}: {total:.3f} seconds to compose and merge. "
                     f"Projected wall-time break-even against compact retrieval is {payback}.")
    lines.extend([
        "", "## Confusion matrices", "",
        "Rows are true roles and columns are predicted roles, in the same order for every arm. "
        "Extra columns capture unsupported, foreign, and obsolete choices.",
    ])
    for name, scores in summaries.items():
        labels = scores["labels"]
        lines.extend(["", f"### {name}", "", "| True / predicted | " + " | ".join(labels) + " |",
                      "| --- |" + " ---: |" * len(labels)])
        for label, values in zip(labels, scores["confusion"], strict=True):
            lines.append(f"| {label} | " + " | ".join(map(str, values)) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--matrices", type=Path)
    args = parser.parse_args()
    run = json.loads(args.result.read_bytes())
    summaries = audit(run)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(make_report(run, summaries), encoding="utf-8")
    if args.matrices:
        args.matrices.parent.mkdir(parents=True, exist_ok=True)
        args.matrices.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
