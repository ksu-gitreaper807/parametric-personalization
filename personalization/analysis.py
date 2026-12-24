"""Build a descriptive report and audit matched experimental conditions."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from personalization.evaluation import aggregate, evaluation_prompt, normalize
from personalization.memory import UserMemory, render_memory


ARM_NAMES = {
    "A": "Frozen baseline",
    "B": "Retrieval",
    "C": "Reloaded LoRA",
    "D": "LoRA + retrieval",
    "W": "Wrong-user LoRA",
    "G": "Generated LoRA",
}


def audit(run: dict) -> dict:
    cases = defaultdict(dict)
    for row in run["rows"]:
        case = cases[row["user_id"], row["task_id"]]
        if row["arm"] in case:
            raise ValueError("Duplicate evaluation row.")
        case[row["arm"]] = row
    required = set(run["metrics"])
    for key, case in cases.items():
        if set(case) != required or len({row["expected"] for row in case.values()}) != 1:
            raise ValueError(f"Unmatched comparison for {key}.")
        for group in (("A", "C", "W", "G"), ("B", "D")):
            if len({case[arm]["prompt_sha256"] for arm in group if arm in case}) > 1:
                raise ValueError(f"Inference prompts differ across matched arms for {key}.")
        for arm, row in case.items():
            if arm in {"A", "C", "W", "G"} and row["retrieved_ids"]:
                raise ValueError(f"Unexpected history in condition {arm}.")
            if arm in {"A", "B"} and row["adapter_user_id"] is not None:
                raise ValueError(f"Unexpected adapter in condition {arm}.")
            if arm in {"C", "D", "G"} and row["adapter_user_id"] != row["user_id"]:
                raise ValueError(f"Wrong adapter in condition {arm}.")
            if arm == "W" and row["adapter_user_id"] in {None, row["user_id"]}:
                raise ValueError("Wrong-user control did not switch adapters.")
    for user_id, training in run.get("adapter_training", {}).items():
        if training["frozen_sha256_before"] != training["frozen_sha256_after"]:
            raise ValueError(f"Frozen-model digest mismatch for {user_id}.")
    return dict(cases)


def companion_report(reference: dict, other: dict, name: str) -> list[str]:
    for key in ("model", "dataset_sha256", "split", "settings"):
        if reference[key] != other[key]:
            raise ValueError(f"Comparison run {name} differs on {key}.")
    ref_cases, other_cases = audit(reference), audit(other)
    arms = list(other["metrics"])
    lines = [
        "", f"## {name}", "",
        "| Metric | Arm or comparator | Correct | Cases |",
        "| --- | --- | ---: | ---: |",
    ]
    metrics = defaultdict(list)
    for key, case in other_cases.items():
        if key not in ref_cases:
            raise ValueError(f"Missing reference case {key}.")
        for arm, row in case.items():
            reference_rows = ref_cases[key]
            baseline = reference_rows["A"]
            if row["prompt_sha256"] != baseline["prompt_sha256"] or row["expected"] != baseline["expected"]:
                raise ValueError(f"Compared prompts or targets differ for {key}.")
            metrics[row["metric"], f"{arm} · {name}"].append(row["correct"])
        for arm, row in ref_cases[key].items():
            metrics[row["metric"], f"{arm} · reference"].append(row["correct"])
    for (metric, comparator), scores in sorted(metrics.items()):
        lines.append(f"| {metric.replace('_', ' ')} | {comparator} | {sum(scores)} | {len(scores)} |")
    if "generator" in other:
        manifest = other["generator"]
        if set(manifest["settings"]["meta_train_users"]) & set(other["user_ids"]):
            raise ValueError("The generated-adapter evaluation includes a meta-training user.")
        if manifest["base_digest_before"] != manifest["base_digest_after"]:
            raise ValueError("The generated-adapter run changed the frozen base.")
        generate_cost = median(row["adapter_generation_seconds"] for row in other["adapter_generation"].values())
        factor_bytes = median(row["generated_factor_bytes"] for row in other["adapter_generation"].values())
        lines.extend([
            "", f"The {manifest['method']} generator uses {manifest['settings']['pool']} pooling. "
            f"The checkpoint is {manifest['generator_bytes']:,} bytes. Median forward-pass adapter generation "
            f"took {generate_cost:.4f} seconds, excluding context encoding. "
            f"Meta-training took {manifest['training_seconds']:.2f} seconds. "
            f"A persisted user adapter used a median of {factor_bytes:,.0f} bytes. "
            f"Target evaluation arms {' and '.join(arms)} received no retrieved records.",
        ])
    return lines


def verify_full_comparison(run: dict, data_path: Path) -> None:
    raw = data_path.read_bytes()
    if run["dataset_sha256"] != sha256(raw).hexdigest():
        raise ValueError("The result and dataset digest differ.")
    if set(run["metrics"]) != set(ARM_NAMES) - {"G"}:
        raise ValueError("Full comparison requires A, B, C, D, and W.")
    dataset = json.loads(raw)
    tasks = {
        (user["id"], task["id"]): task
        for user in dataset["users"]
        for task in user[run["split"]]
    }
    histories = {user["id"]: UserMemory(user["training"]) for user in dataset["users"]}
    cases = audit(run)
    if tasks.keys() != cases.keys():
        raise ValueError("The result omitted one or more held-out tasks or users.")
    if set(run["adapter_training"]) != histories.keys():
        raise ValueError("Training records are missing for one or more adapters.")
    for key, task in tasks.items():
        if cases[key]["A"]["expected"] != task["answer"]:
            raise ValueError(f"The result expected answer differs for {key}.")
        base_hash = sha256(evaluation_prompt(task).encode("utf-8")).hexdigest()
        if cases[key]["A"]["prompt_sha256"] != base_hash:
            raise ValueError(f"The stored baseline prompt differs for {key}.")
        memory = histories[key[0]].retrieve(task["prompt"], task["date"], run["settings"]["retrieval_limit"])
        retrieval_hash = sha256(evaluation_prompt(task, render_memory(memory)).encode("utf-8")).hexdigest()
        for arm in ("B", "D"):
            row = cases[key][arm]
            if row["retrieved_ids"] != [item["id"] for item in memory] or row["prompt_sha256"] != retrieval_hash:
                raise ValueError(f"Stored retrieval differs from the training-history retrieval for {key}.")
    for arm, score in run["metrics"].items():
        if aggregate([case[arm] for case in cases.values()]) != score:
            raise ValueError(f"Stored metrics disagree with the underlying cases for {arm}.")


def temporal_report(run: dict) -> list[str]:
    lines = [
        "", "## Temporal replay", "",
        f"The replay follows {run['user_id']} through three events. Each gradient-based publication retrains from the available snapshot. Periodic publication uses a {run['period']}-event window. The generated adapter uses a forward pass at each snapshot.",
        "",
        "| Date | Policy | Active version | Planning day predicted | Expected | Retained project choice |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    outcomes = {(row["date"], row["policy"], row["task_id"]): row for row in run["rows"]}
    for row in run["rows"]:
        if row["task_id"] != "current-planning-day":
            continue
        retained = outcomes[row["date"], row["policy"], "project-choice"]["correct"]
        lines.append(f"| {row['date']} | {row['policy']} | {row.get('version', '—')} | "
                     f"{row['answer'] or 'Unparsed'} | {row['expected']} | {'yes' if retained else 'no'} |")
    deletion = run["external_deletion"]
    lines.extend([
        "", f"After deleting `{deletion['deleted_record']}` from the materialized external store, "
        f"the saved adapter hash was {'unchanged' if deletion['parameter_file_unchanged'] else 'different'} "
        f"and its no-history reply was {'unchanged' if deletion['parametric_response_unchanged'] else 'different'}. "
        "This check concerns external deletion. Establishing unlearning would require a separately trained or regenerated baseline and evidence across prompts.",
    ])
    return lines


def make_report(run: dict) -> str:
    cases = audit(run)
    model = run["model"]
    lines = [
        "# Paired personalization benchmark", "",
        f"{run['environment']['gpu']} · {model['model_id']} · revision `{model['revision']}` · {model['dtype']}.",
        f"Dataset `{run['dataset']['version']}`, {run['split']} split, {len(run['user_ids'])} synthetic users.",
        f"Dataset SHA-256 `{run['dataset_sha256']}`.", "",
        "## Exact generated answers", "",
        "| Metric | Arm | Correct | Cases | Parse failures | Missing explanation fields |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for arm, scores in run["metrics"].items():
        for metric, score in scores.items():
            lines.append(
                f"| {metric.replace('_', ' ')} | {arm} | {score['correct']} | {score['count']} | "
                f"{score['parse_failures']} | {score['missing_explanation_fields']} |"
            )
    fact_rows = [row for row in run["rows"] if row["metric"] == "factual_recall"]
    if fact_rows:
        lines.extend([
            "", "## Factual answer format diagnostic", "",
            "This post hoc check looks for the first quoted answer field in each raw response. The primary score above requires a valid JSON object.", "",
            "| Arm | Raw field matches expected | Valid JSON answer matches | Cases |",
            "| --- | ---: | ---: | ---: |",
        ])
        for arm in run["metrics"]:
            rows = [row for row in fact_rows if row["arm"] == arm]
            values = [re.search(r'"answer"\s*:\s*"([^"]+)"', row["response"]) for row in rows]
            exact = sum(
                match is not None and normalize(match.group(1)) == normalize(row["expected"])
                for match, row in zip(values, rows, strict=True)
            )
            lines.append(f"| {arm} | {exact} | {sum(row['correct'] for row in rows)} | {len(rows)} |")
    lines.extend([
        "", "## Constrained choice scores", "",
        "These scores force a choice among the listed labels after a fixed JSON prefix. The margin is the logit of the expected label minus the best alternative.",
        "",
        "| Arm | Correct | Cases | Median margin |",
        "| --- | ---: | ---: | ---: |",
    ])
    for arm in run["metrics"]:
        scored = [row for row in run["rows"] if row["arm"] == arm and "correct_choice_margin" in row]
        if scored:
            lines.append(f"| {arm} | {sum(row['constrained_correct'] for row in scored)} | {len(scored)} | "
                         f"{median(row['correct_choice_margin'] for row in scored):.3f} |")
    lines.extend([
        "", "## Paired preference contrasts", "",
        "Wins and losses use exact generated answers on project choice and generalization tasks. Ties include cases where both arms miss.",
        "",
        "| Contrast | Wins | Ties | Losses |",
        "| --- | ---: | ---: | ---: |",
    ])
    for first, second in (("C", "A"), ("B", "C"), ("D", "B"), ("D", "C"), ("C", "W")):
        differences = [
            int(case[first]["correct"]) - int(case[second]["correct"])
            for case in cases.values()
            if first in case and second in case and case[first]["metric"] in {"preference_prediction", "generalization"}
        ]
        if differences:
            lines.append(f"| {first} vs {second} | {differences.count(1)} | {differences.count(0)} | {differences.count(-1)} |")
    lines.extend([
        "", "## Inference feasibility", "",
        "Values are medians across requests. The CUDA peak includes resident model weights. Generation excludes adapter activation and constrained option scoring.",
        "",
        "| Arm | Input tokens | Output tokens | Context used | Generation (s) | Tokens/s | Peak allocated (GiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in run["metrics"]:
        rows = [row for row in run["rows"] if row["arm"] == arm]
        lines.append(
            f"| {arm} | {median(row['input_tokens'] for row in rows):.1f} | "
            f"{median(row['generated_tokens'] for row in rows):.1f} | "
            f"{100 * median(row['input_tokens'] / row['context_window_tokens'] for row in rows):.3f}% | "
            f"{median(row['generation_seconds'] for row in rows):.3f} | "
            f"{median(row['generated_tokens'] / row['generation_seconds'] for row in rows):.2f} | "
            f"{median(row['peak_allocated_bytes'] for row in rows) / 2**30:.3f} |"
        )
    lines.extend([
        "", "## Adapter training", "",
        "| User | Objective | Seconds | Peak allocated (GiB) | Adapter bytes | Last validation loss |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for user, training in run.get("adapter_training", {}).items():
        lines.append(
            f"| {user} | {training['settings']['objective']} | {training['training_seconds']:.3f} | "
            f"{training['training_peak_allocated_bytes'] / 2**30:.3f} | {training['adapter_bytes']} | "
            f"{training['epochs'][-1]['validation_loss']:.4f} |"
        )
    demo = cases.get(("user-02", "project-choice"), {})
    if demo:
        lines.extend(["", "## Held-out systems project", "", "The authored preference for this profile is C."])
        for arm, row in demo.items():
            response = " ".join(row["response"].split())
            lines.extend(["", f"**{arm} · {ARM_NAMES[arm]}**", "", f"> {response}"])
    lines.extend([
        "", "## Limits", "",
        "This dataset uses authored labels and repeats broad preference themes across users. The tasks within a profile are correlated. These results are descriptive and do not establish effects in a real-user population. The calibration task tests one kind of abstention. The unrelated arithmetic task probes only a narrow slice of interference. Format checks record explanation fields without validating their factual support.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--comparison", nargs=2, action="append", metavar=("NAME", "RESULT"), default=[])
    parser.add_argument("--temporal", type=Path)
    parser.add_argument("--verify-full", type=Path, metavar="DATASET")
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding="utf-8"))
    if args.verify_full:
        verify_full_comparison(result, args.verify_full)
    report = make_report(result)
    if args.verify_full:
        data = json.loads(args.verify_full.read_bytes())
        history_sizes = [
            len(json.dumps(user["training"], ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            for user in data["users"]
        ]
        report += (
            "\n## External storage\n\n"
            f"The median compact JSON representation of one user's permitted retrieval history is "
            f"{median(history_sizes):,.0f} bytes. Retrieval uses this history in memory and builds no persistent index. "
            "The hybrid arm requires both the history and the user adapter.\n"
        )
    for name, path in args.comparison:
        other = json.loads(Path(path).read_text(encoding="utf-8"))
        report += "\n".join(companion_report(result, other, name)) + "\n"
    if args.temporal:
        report += "\n".join(temporal_report(json.loads(args.temporal.read_text(encoding="utf-8")))) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
