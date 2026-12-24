"""Replay recorded coding actions and report the combined serving gate."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

from personalization.evaluation import parse_response
from personalization.memory import UserMemory, render_memory
from personalization.outcome_checks import check_action, write_utility
from personalization.outcome_tasks import CUTOFF, EVAL_QUERIES, REPOS, TRAIN_REPOS, VALIDATION_REPOS, action_prompt, events, test_cohort


MODES = ("all-writes", "outcome-bce", "outcome-infonce", "oracle-write")
ARMS = ("frozen", "retrieval", *MODES)
EXECUTABLE = {"implementation", "verify", "report"}


def audit(run: dict) -> dict:
    settings = run["settings"]
    test_repos = test_cohort(settings)
    actual_splits = [run[name] for name in ("train_repos", "validation_repos", "test_repos")]
    expected_splits = [[repo.key for repo in split] for split in (TRAIN_REPOS, VALIDATION_REPOS, test_repos)]
    if actual_splits != expected_splits or run["base_digest_before"] != run["base_digest_after"]:
        raise ValueError("Split or frozen checkpoint mismatch.")
    corpus_repos = REPOS if settings.get("cohort") != "fresh" else (*TRAIN_REPOS, *VALIDATION_REPOS, *test_repos)
    records = [{"repo": asdict(repo), "events": [asdict(item) for item in events(repo)]} for repo in corpus_repos]
    if sha256(json.dumps(records, sort_keys=True).encode()).hexdigest() != run["corpus_sha256"]:
        raise ValueError("Fixture digest differs.")
    repos = {repo.key: repo for repo in test_repos}
    paired = defaultdict(dict)
    for row in run["rows"]:
        key = row["repo"], row["task"]
        arm = row["arm"]
        if key[0] not in repos or key[1] not in EVAL_QUERIES or arm not in ARMS or arm in paired[key]:
            raise ValueError(f"Invalid or duplicate proposal for {key}.")
        repo = repos[key[0]]
        query = EVAL_QUERIES[key[1]]
        evidence = UserMemory([item.observation() for item in events(repo)]).retrieve(query, CUTOFF, 6) if arm == "retrieval" else []
        prompt = action_prompt(query, render_memory(evidence))
        if row["prompt_sha256"] != sha256(prompt.encode()).hexdigest() or row["retrieved_ids"] != [item["id"] for item in evidence]:
            raise ValueError(f"Unexpected prompt or retrieval for {key}: {arm}.")
        parsed = parse_response(row["response"]).get("answer")
        action = parsed.strip() if isinstance(parsed, str) else None
        if row["answer"] != action or row["result"] != asdict(check_action(repo, key[1], action)):
            raise ValueError(f"Replayed outcome differs for {key}: {arm}.")
        paired[key][arm] = row
    if len(paired) != len(repos) * len(EVAL_QUERIES) or any(set(case) != set(ARMS) for case in paired.values()):
        raise ValueError("Incomplete paired benchmark.")
    for repo_id, repo in repos.items():
        items = {item.key: item for item in events(repo)}
        labels = {key: asdict(write_utility(repo, item)) for key, item in items.items()}
        if run["test_event_outcomes"][repo_id] != labels:
            raise ValueError(f"Recorded labels differ for {repo_id}.")
        useful = {key for key, outcome in labels.items() if outcome["ok"]}
        for mode in MODES:
            writer = run["writers"][repo_id][mode]
            selected = writer["selected"]
            if len(selected) != len(set(selected)) or not set(selected) <= items.keys():
                raise ValueError(f"Invalid writer records for {repo_id}: {mode}.")
            if writer["selected_useful"] != len(useful.intersection(selected)) or writer["selected_failed"] != len(set(selected) - useful):
                raise ValueError(f"Recorded selection quality differs for {repo_id}: {mode}.")
            if mode.startswith("outcome-") and len(selected) > run["settings"]["write_budget"]:
                raise ValueError(f"Write budget exceeded for {repo_id}: {mode}.")
            if mode == "oracle-write" and set(selected) != useful:
                raise ValueError(f"Oracle selected a non-verified action for {repo_id}.")
            if writer["examples_per_step"] != sum(items[key].action is not None for key in selected):
                raise ValueError(f"Writer training examples differ from the selected records for {repo_id}: {mode}.")
    return dict(paired)


def summarize(rows: list[dict]) -> dict:
    return {
        "success": sum(row["result"]["ok"] for row in rows),
        "tasks": Counter(row["task"] for row in rows if row["result"]["ok"]),
        "executed_success": sum(row["result"]["ok"] for row in rows if row["task"] in EXECUTABLE),
        "tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["generated_tokens"] for row in rows),
        "cuda_seconds": sum(row["generation_cuda_seconds"] for row in rows),
        "request_seconds": sum(row["request_seconds"] for row in rows),
    }


def gate(baseline: dict, candidate: dict) -> tuple[bool, bool, bool]:
    return (
        candidate["tokens"] < baseline["tokens"],
        candidate["cuda_seconds"] < baseline["cuda_seconds"] and candidate["request_seconds"] < baseline["request_seconds"],
        candidate["success"] > baseline["success"]
        and all(candidate["tasks"][key] >= baseline["tasks"][key] for key in ("implementation", "verify")),
    )


def make_report(run: dict) -> str:
    paired = audit(run)
    summaries = {arm: summarize([case[arm] for case in paired.values()]) for arm in ARMS}
    count = len(paired)
    repo_count = len(run["test_repos"])
    executable_count = sum(key[1] in EXECUTABLE for key in paired)
    lines = [
        "# Outcome-trained writes for coding agents", "",
        f"{count} paired decisions on {repo_count} unseen fixtures on {run['environment']['gpu']}. "
        "Verification and patch routing run repository unit tests. Artifact placement is checked on disk. "
        "Workflow and uncertainty use fixture contracts. The [protocol](../docs/outcome-trained-writes.md) defines the bounded action catalog.",
        "",
        "| Arm | Successful actions | Executable cases | Input tokens | Output tokens | CUDA generation (s) | Request time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, summary in summaries.items():
        lines.append(f"| {arm} | {summary['success']}/{count} | {summary['executed_success']}/{executable_count} | "
                     f"{summary['tokens']:,} | {summary['output_tokens']:,} | {summary['cuda_seconds']:.3f} | "
                     f"{summary['request_seconds']:.3f} |")
    lines.extend(["", "## Results by action", "", "| Action | " + " | ".join(ARMS) + " |",
                  "| --- |" + " ---: |" * len(ARMS)])
    for task in EVAL_QUERIES:
        lines.append(f"| {task} | " + " | ".join(f"{summaries[arm]['tasks'][task]}/{repo_count}" for arm in ARMS) + " |")
    baseline = summaries["retrieval"]
    lines.extend(["", "## Joint serving gate", "",
                  "| Learned mode | Less context | Less compute | Better outcome | All three |",
                  "| --- | --- | --- | --- | --- |"])
    for mode in ("outcome-bce", "outcome-infonce"):
        checks = gate(baseline, summaries[mode])
        lines.append(f"| {mode} | " + " | ".join("pass" if item else "fail" for item in (*checks, all(checks))) + " |")
    lines.extend([
        "", "## Write selection and one-time cost", "",
        "| Mode | Useful records selected | Failed-action or irrelevant records selected | Literal writer training (s) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for mode in MODES:
        records = [row[mode] for row in run["writers"].values()]
        lines.append(f"| {mode} | {sum(row['selected_useful'] for row in records)} | "
                     f"{sum(row['selected_failed'] for row in records)} | {sum(row['writer_seconds'] for row in records):.2f} |")
    lines.append("")
    for mode, training in run["gate_training"].items():
        setup = run["gate_label_creation_seconds"] + training["training_seconds"] + training.get("calibration_seconds", 0.0)
        setup += sum(row[mode]["writer_seconds"] + row[mode].get("merge_seconds", 0.0) for row in run["writers"].values())
        saving = baseline["request_seconds"] - summaries[mode]["request_seconds"]
        payback = f"{ceil(count * setup / saving)} comparable requests across these repositories" if saving > 0 else "no request-time break-even"
        lines.append(f"- {mode}: {setup:.2f} seconds for fixture labeling, gate training, and literal writes. "
                     f"The measured request mix implies {payback}, assuming stable timings and no rewrites.")
    lines.extend([
        "",
        "The serving table excludes offline training and execution of the proposed action. CUDA generation time is a timing proxy. "
        "Oracle-write is a diagnostic with held-out fixture outcomes available to its selector. It cannot qualify as a learned deployment arm.",
        "",
    ])
    if run["settings"].get("merge_serving"):
        lines.extend([
            "Serving groups each repo and arm to merge its adapter into the frozen layers once. Arm order is randomized per repo. "
            "Merge time is included in the one-time cost. The base weights are restored after each group.",
            "",
        ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = make_report(json.loads(args.result.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
