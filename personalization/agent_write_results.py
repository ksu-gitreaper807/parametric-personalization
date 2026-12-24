"""Audit selective-write results and report the InfoNCE ablation."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from personalization.agent_write_tasks import REPOSITORIES, history_for, tasks_for_repo
from personalization.evaluation import evaluation_prompt, score_response
from personalization.joint_results import recovered_correct, strict_correct
from personalization.memory import UserMemory, render_memory


MODES = ("all-records", "learned-write", "learned-write-infonce")
ARMS = ("frozen", "retrieval", *MODES)


def audit(run: dict) -> dict:
    repos = {repo.id: repo for repo in REPOSITORIES}
    train_ids = set(run["settings"]["meta_train_repos"])
    test_ids = set(run["settings"]["meta_test_repos"])
    if train_ids & test_ids or train_ids | test_ids != repos.keys():
        raise ValueError("The coding test repositories must be held out.")
    corpus = [{"repo": asdict(repo), "history": history_for(repo), "tasks": tasks_for_repo(repo)} for repo in REPOSITORIES]
    if sha256(json.dumps(corpus, sort_keys=True).encode("utf-8")).hexdigest() != run["corpus_sha256"]:
        raise ValueError("The results use a different repository catalog.")
    if run["base_digest_before"] != run["base_digest_after"]:
        raise ValueError("The frozen model hash changed during training.")
    tasks = {(repo_id, task["id"]): task for repo_id in test_ids for task in tasks_for_repo(repos[repo_id])}
    memories = {repo_id: UserMemory(history_for(repos[repo_id])) for repo_id in test_ids}
    paired = defaultdict(dict)
    for row in run["rows"]:
        key = row["repo_id"], row["task_id"]
        arm = row["arm"]
        if key not in tasks or arm not in ARMS or arm in paired[key]:
            raise ValueError(f"Unknown or repeated result for {key}: {arm}")
        task = tasks[key]
        if any(row[field] != value for field, value in score_response(task, row["response"]).items()):
            raise ValueError(f"Score does not match the recorded output for {key}.")
        retrieved = memories[key[0]].retrieve(task["prompt"], task["date"], 6) if arm == "retrieval" else []
        prompt = evaluation_prompt(task, render_memory(retrieved))
        if row["retrieved_ids"] != [item["id"] for item in retrieved] or row["prompt_sha256"] != sha256(prompt.encode()).hexdigest():
            raise ValueError(f"Recorded evidence or prompt differs for {key}: {arm}")
        paired[key][arm] = row
    if paired.keys() != tasks.keys() or any(set(case) != set(ARMS) for case in paired.values()):
        raise ValueError("One or more held-out cases lack a matched arm.")
    if set(run["writes"]) != test_ids or set(run["training"]) != set(MODES):
        raise ValueError("Missing training or write audit.")
    for repo_id, modes in run["writes"].items():
        eligible = {row["id"] for row in history_for(repos[repo_id])}
        if set(modes) != set(MODES):
            raise ValueError(f"Missing write audits for {repo_id}.")
        for mode, decision in modes.items():
            retained, skipped = decision["written_records"], decision["skipped_records"]
            budget = len(eligible) if mode == "all-records" else run["settings"]["write_budget"]
            if len(retained) > budget or set(retained + skipped) != eligible or len(retained + skipped) != len(eligible):
                raise ValueError(f"Invalid write selection for {repo_id}: {mode}")
            if mode == "all-records" and skipped:
                raise ValueError(f"The all-records control skipped records for {repo_id}.")
    return dict(paired)


def make_report(run: dict) -> str:
    paired = audit(run)
    count = len(paired)
    lines = [
        "# Coding-agent selective-weight pilot",
        "",
        f"{count} matched tool and workflow decisions on {len(run['writes'])} unseen synthetic repositories. "
        f"The experiment ran on {run['environment']['gpu']} in {run['model']['dtype']}. "
        "The frozen base hash is unchanged. Only retrieval includes history in the question prompt.",
        "",
        "| Arm | Correct JSON + fields | Recovered answers | Median prompt tokens | GPU generation sum (s) | Request time sum (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        rows = [case[arm] for case in paired.values()]
        lines.append(
            f"| {arm} | {sum(strict_correct(row) for row in rows)}/{count} | "
            f"{sum(recovered_correct(row) for row in rows)}/{count} | "
            f"{median(row['input_tokens'] for row in rows):.1f} | "
            f"{sum(row['generation_cuda_seconds'] for row in rows):.3f} | "
            f"{sum(row['request_seconds'] for row in rows):.3f} |"
        )
    lines.extend(["", "## What was written", "", "| Repository | Arm | Retained | Skipped |",
                  "| --- | --- | --- | --- |"])
    for repo_id, decisions in run["writes"].items():
        for mode in MODES:
            selection = decisions[mode]
            retained = ", ".join(selection["written_records"]) or "None"
            skipped = ", ".join(selection["skipped_records"]) or "None"
            lines.append(f"| {repo_id} | {mode} | {retained} | {skipped} |")
    comparisons = [
        int(recovered_correct(case["learned-write-infonce"])) - int(recovered_correct(case["learned-write"]))
        for case in paired.values()
    ]
    lines.extend([
        "", "## InfoNCE comparison", "",
        f"Compared with learning the gate from answer loss and write cost alone, the InfoNCE arm wins "
        f"{comparisons.count(1)} matched cases, ties {comparisons.count(0)}, and loses {comparisons.count(-1)}.",
        "",
        "| Training arm | Loop time (s) | Last mean answer loss | Last mean InfoNCE loss | Last mean records per episode |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for mode, training in run["training"].items():
        last = training["trace"][-1]
        lines.append(f"| {mode} | {training['training_seconds']:.2f} | {last['answer_loss']:.4f} | "
                     f"{last['infonce_loss']:.4f} | {last['selected_records']:.2f} |")
    lines.extend([
        "", "Adapter build time and the one-time training loop are separate from the request-time table. "
        "The GPU generation interval is a timing proxy. The benchmark scores proposed commands and workflow decisions. "
        "Establishing patch success requires execution-based evaluations.",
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
