"""Apply the predeclared three-way gate to the compact-memory experiment."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
from statistics import median

from personalization.compact_memory import compact_prompt
from personalization.compact_tasks import tasks_for
from personalization.evaluation import evaluation_prompt, normalize, score_response
from personalization.memory import UserMemory, render_memory


ARMS = ("B", "E", "F")
NAMES = {"B": "Full retrieval", "E": "Compact retrieval", "F": "Compact hybrid"}
PROTECTED = ("factual_recall", "temporal_adaptation", "calibration")
ANSWER_FIELD = re.compile(r'"answer"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+|null)(?=\s*(?:[,}]|$))')
ABSTENTIONS = {"unknown", "insufficient information", "cannot determine", "undetermined", "null"}


def recovered_correct(row: dict) -> bool:
    expected = normalize(row["expected"])
    if row["parsed"]:
        answer = row["answer"]
    else:
        match = ANSWER_FIELD.search(row["response"])
        if match is None:
            return False
        try:
            value = json.loads(match.group(1))
        except json.JSONDecodeError:
            return False
        answer = "null" if value is None else normalize(str(value))
    if expected == "unknown" and answer in ABSTENTIONS:
        return True
    if expected in {"a", "b", "c"}:
        choice = re.fullmatch(r"(?:option\s+)?([abc])[.)]?", answer)
        return choice is not None and choice.group(1) == expected
    return answer == expected


def strict_correct(row: dict) -> bool:
    return row["correct"] and row["fields_present"]


def summarize(rows: list[dict]) -> dict:
    metrics = defaultdict(list)
    for row in rows:
        metrics[row["metric"]].append(row)
    return {
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["generated_tokens"] for row in rows),
        "cuda_seconds": sum(row["generation_cuda_seconds"] for row in rows),
        "request_seconds": sum(row["request_seconds"] for row in rows),
        "request_median_seconds": median(row["request_seconds"] for row in rows),
        "strict": sum(strict_correct(row) for row in rows),
        "recovered": sum(recovered_correct(row) for row in rows),
        "by_metric": {
            metric: {
                "strict": sum(strict_correct(row) for row in subset),
                "recovered": sum(recovered_correct(row) for row in subset),
                "count": len(subset),
            }
            for metric, subset in metrics.items()
        },
    }


def joint_gate(baseline: dict, candidate: dict) -> dict:
    return {
        "context": candidate["input_tokens"] < baseline["input_tokens"],
        "compute": candidate["cuda_seconds"] < baseline["cuda_seconds"]
        and candidate["request_seconds"] < baseline["request_seconds"],
        "answers": candidate["strict"] > baseline["strict"]
        and candidate["recovered"] > baseline["recovered"]
        and all(
            candidate["by_metric"][metric]["recovered"] >= baseline["by_metric"][metric]["recovered"]
            for metric in PROTECTED
        ),
    }


def paired_rows(run: dict, data_bytes: bytes) -> dict:
    if sha256(data_bytes).hexdigest() != run["dataset_sha256"]:
        raise ValueError("The training dataset differs from the benchmark manifest.")
    users = json.loads(data_bytes)["users"]
    tasks = {user["id"]: tasks_for(user, run.get("task_set", "october")) for user in users}
    memories = {user["id"]: UserMemory(user["training"]) for user in users}
    definition = json.dumps(tasks, sort_keys=True, ensure_ascii=False).encode("utf-8")
    if sha256(definition).hexdigest() != run["heldout_sha256"]:
        raise ValueError("The held-out task definition differs from the benchmark manifest.")
    expected = {(user_id, task["id"]): task for user_id, entries in tasks.items() for task in entries}
    paired = defaultdict(dict)
    for row in run["rows"]:
        key = row["user_id"], row["task_id"]
        if row["arm"] in paired[key] or key not in expected or row["arm"] not in ARMS:
            raise ValueError(f"Invalid or repeated evaluation row for {key}.")
        if any(row[field] != expected[key][task_field] for field, task_field in (("expected", "answer"), ("metric", "metric"))):
            raise ValueError(f"Invalid answer key or metric for {key}.")
        if any(row[field] != value for field, value in score_response(expected[key], row["response"]).items()):
            raise ValueError(f"The recorded response score differs for {key}.")
        paired[key][row["arm"]] = row
    if paired.keys() != expected.keys() or any(set(case) != set(ARMS) for case in paired.values()):
        raise ValueError("Incomplete paired benchmark.")
    limit = run["settings"]["retrieval_limit"]
    for key, case in paired.items():
        task, memory = expected[key], memories[key[0]]
        full_records = memory.retrieve(task["prompt"], task["date"], limit)
        full_prompt = evaluation_prompt(task, render_memory(full_records))
        compact, compact_ids = compact_prompt(task, memory, limit, run.get("response_format", "concise"))
        for arm, row in case.items():
            prompt, ids = (full_prompt, [entry["id"] for entry in full_records]) if arm == "B" else (compact, compact_ids)
            if row["prompt_sha256"] != sha256(prompt.encode("utf-8")).hexdigest() or row["retrieved_ids"] != ids:
                raise ValueError(f"The recorded prompt or evidence differs for {arm} on {key}.")
    return dict(paired)


def make_report(run: dict, pairs: dict) -> str:
    summaries = {arm: summarize([case[arm] for case in pairs.values()]) for arm in ARMS}
    count = len(pairs)
    lines = [
        "# Joint compute, context, and answers pilot",
        "",
        f"{count} {run.get('task_set', 'october').capitalize()} questions per arm on {run['environment']['gpu']}. "
        "The [prospective protocol](../docs/joint-study.md) defines the gates and the measured intervals.",
        "",
        "| Policy | Prompt tokens | Generated tokens | CUDA generation (s) | Request sum (s) | Median request (s) | Strict | Recovered |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        summary = summaries[arm]
        lines.append(
            f"| {NAMES[arm]} | {summary['input_tokens']:,} | {summary['output_tokens']:,} | "
            f"{summary['cuda_seconds']:.3f} | {summary['request_seconds']:.3f} | "
            f"{summary['request_median_seconds']:.3f} | {summary['strict']}/{count} | {summary['recovered']}/{count} |"
        )
    lines.extend([
        "", "## Paired effects against full retrieval", "",
        "| Policy | Median prompt tokens freed | Window freed | Median request delta (s) | Recovered wins | Recovered ties | Recovered losses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ("E", "F"):
        saved = median(case["B"]["input_tokens"] - case[arm]["input_tokens"] for case in pairs.values())
        occupancy = median(
            100 * (case["B"]["input_tokens"] - case[arm]["input_tokens"]) / case["B"]["context_window_tokens"]
            for case in pairs.values()
        )
        time_delta = median(case[arm]["request_seconds"] - case["B"]["request_seconds"] for case in pairs.values())
        decisions = [int(recovered_correct(case[arm])) - int(recovered_correct(case["B"])) for case in pairs.values()]
        lines.append(f"| {NAMES[arm]} | {saved:,.1f} | {occupancy:.3f} percentage points | {time_delta:+.3f} | "
                     f"{decisions.count(1)} | {decisions.count(0)} | {decisions.count(-1)} |")
    lines.extend(["", "## Quality by task", "", "| Task | Full retrieval | Compact retrieval | Compact hybrid |",
                  "| --- | ---: | ---: | ---: |"])
    for metric, info in sorted(summaries["B"]["by_metric"].items()):
        scores = " | ".join(f"{summaries[arm]['by_metric'][metric]['recovered']}/{info['count']}" for arm in ARMS)
        lines.append(f"| {metric.replace('_', ' ')} | {scores} |")
    lines.extend(["", "## Joint gate", "", "| Policy | Context saved | Compute saved | Better answers | All three |",
                  "| --- | --- | --- | --- | --- |"])
    for arm in ("E", "F"):
        gate = joint_gate(summaries["B"], summaries[arm])
        statuses = " | ".join("pass" if result else "fail" for result in (*gate.values(), all(gate.values())))
        lines.append(f"| {NAMES[arm]} | {statuses} |")
    setup = sum(cost["activation_seconds"] + cost["prior_training_loop_seconds"] for cost in run["adapter_costs"].values())
    saved_seconds = summaries["B"]["request_seconds"] - summaries["F"]["request_seconds"]
    if saved_seconds > 0:
        payback = f"{ceil(setup * count / saved_seconds)} comparable requests across the same six profiles"
    else:
        payback = "no payback at the observed serving cost"
    lines.extend([
        "", "## Adapter amortization", "",
        f"Compact hybrid adds {setup:.2f} seconds of recorded initial adapter loading and prior training-loop time "
        f"across six profiles. The projected wall-time break-even is {payback}. "
        "This uses the same request mix and excludes future retraining, model startup, and calibration.",
        f"Including this one-time cost, the observed workload totals {summaries['F']['request_seconds'] + setup:.2f} "
        f"seconds for compact hybrid and {summaries['B']['request_seconds']:.2f} seconds for full retrieval.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic-v1.json"))
    args = parser.parse_args()
    run = json.loads(args.result.read_bytes())
    report = make_report(run, paired_rows(run, args.dataset.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
