"""Audit and summarize compute, context, and answer-quality trade-offs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median, quantiles

from personalization.analysis import ARM_NAMES, audit, verify_full_comparison
from personalization.evaluation import normalize


ARMS = ("A", "B", "C", "D", "W")


def request_seconds(row: dict) -> float:
    return row["prompt_preparation_seconds"] + row["adapter_activation_seconds"] + row["inference_seconds"]


def raw_fact_match(row: dict) -> bool:
    value = re.search(r'"answer"\s*:\s*"([^"]+)"', row["response"])
    return value is not None and normalize(value.group(1)) == normalize(row["expected"])


def paired_comparison(cases: dict, first: str, second: str) -> dict:
    verdicts = Counter(int(case[first]["correct"]) - int(case[second]["correct"]) for case in cases.values())
    token_savings = [case[second]["input_tokens"] - case[first]["input_tokens"] for case in cases.values()]
    elapsed = [request_seconds(case[first]) - request_seconds(case[second]) for case in cases.values()]
    choice = [
        case[first]["choice_scoring_seconds"] - case[second]["choice_scoring_seconds"]
        for case in cases.values()
        if case[first]["choice_scoring_seconds"] is not None and case[second]["choice_scoring_seconds"] is not None
    ]
    return {
        "wins": verdicts[1],
        "ties": verdicts[0],
        "losses": verdicts[-1],
        "faster_requests": sum(delta < 0 for delta in elapsed),
        "median_seconds_delta": median(elapsed),
        "median_tokens_saved": median(token_savings),
        "choice_cases": len(choice),
        "median_choice_ms_delta": 1_000 * median(choice) if choice else None,
    }


def quality_rows(rows: list[dict]) -> dict:
    choice_rows = [row for row in rows if "constrained_correct" in row]
    facts = [row for row in rows if row["metric"] == "factual_recall"]
    return {
        "strict": sum(row["correct"] for row in rows),
        "parsed": sum(row["parsed"] for row in rows),
        "complete": sum(row["correct"] and row["fields_present"] for row in rows),
        "choice_hits": sum(row["constrained_correct"] for row in choice_rows),
        "choice_count": len(choice_rows),
        "raw_facts": sum(raw_fact_match(row) for row in facts),
        "fact_count": len(facts),
    }


def make_report(run: dict) -> str:
    cases = audit(run)
    total_cases = len(cases)
    by_arm = {arm: [case[arm] for case in cases.values()] for arm in ARMS}
    users = run["user_ids"]
    training = run["adapter_training"]
    context_window = next(iter(cases.values()))["A"]["context_window_tokens"]
    lines = [
        "# Compute, context, and answer quality",
        "",
        f"Matched analysis of {total_cases} user-task pairs across five arms on {run['environment']['gpu']} "
        f"with {run['model']['dtype']} weights. Each arm answers the same ten tasks for each of the six synthetic users.",
        "",
        "## Context-window use",
        "",
        "Window share describes the prompt before generation. Median free tokens describe space left after the prompt, before reserving generation tokens.",
        "",
        "| Arm | Median input tokens | Prompt window share | Median free tokens | Total input tokens | Total output tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, rows in by_arm.items():
        tokens = median(row["input_tokens"] for row in rows)
        lines.append(
            f"| {arm} · {ARM_NAMES[arm]} | {tokens:,.1f} | {100 * tokens / context_window:.3f}% | "
            f"{context_window - tokens:,.1f} | {sum(row['input_tokens'] for row in rows):,} | "
            f"{sum(row['generated_tokens'] for row in rows):,} |"
        )
    retrieved_tokens = sum(row["input_tokens"] for row in by_arm["D"])
    parametric_tokens = sum(row["input_tokens"] for row in by_arm["C"])
    tokens_saved = retrieved_tokens - parametric_tokens
    no_history = paired_comparison(cases, "C", "D")
    lines.extend([
        "",
        f"Removing retrieval with the adapter held fixed saves {tokens_saved:,} prompt tokens over {total_cases} calls "
        f"({100 * tokens_saved / retrieved_tokens:.1f}% of D's input tokens) and "
        f"{no_history['median_tokens_saved']:,.0f} tokens per matched request at the median. "
        f"That frees {100 * no_history['median_tokens_saved'] / context_window:.2f} percentage points of the "
        f"{context_window:,}-token window. The baseline uses the same prompt budget as LoRA.",
        "",
        "## Measured compute costs",
        "",
        "Request time sums recorded prompt preparation, adapter activation, and inference (tokenization, generation, and decoding). "
        "Checkpoint startup, training, and evaluation-only scoring are separate. CUDA peak allocation includes resident weights.",
        "",
        "| Arm | Median request (s) | P90 request (s) | Sum of requests (s) | Median peak allocated (GiB) | Median choice forward (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, rows in by_arm.items():
        times = [request_seconds(row) for row in rows]
        choice_times = [row["choice_scoring_seconds"] for row in rows if row["choice_scoring_seconds"] is not None]
        lines.append(
            f"| {arm} | {median(times):.3f} | {quantiles(times, n=10, method='inclusive')[-1]:.3f} | "
            f"{sum(times):.2f} | {median(row['peak_allocated_bytes'] for row in rows) / 2**30:.3f} | "
            f"{1_000 * median(choice_times):.1f} |"
        )
    lines.extend([
        "",
        "| First arm vs second | Median request delta (s) | First arm faster | Median choice-forward delta (ms) | Choice pairs |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for first, second in (("A", "B"), ("C", "D"), ("C", "B"), ("D", "B"), ("C", "A")):
        result = paired_comparison(cases, first, second)
        lines.append(
            f"| {first} vs {second} | {result['median_seconds_delta']:+.3f} | "
            f"{result['faster_requests']}/{total_cases} | {result['median_choice_ms_delta']:+.1f} | {result['choice_cases']} |"
        )
    training_times = [item["training_seconds"] for item in training.values()]
    lines.extend([
        "",
        "The choice forward runs the same scoring operation once per prompt, without autoregressive generation. "
        "Shorter prompts reduce its measured wall time with model weights held fixed. It includes input preparation "
        "and score readout. This gives a practical prompt-processing comparison. The trace contains no GPU energy, FLOP, or isolated prefill measurements.",
        "",
        f"The logged LoRA training loop costs {median(training_times):.2f} seconds per profile at the median "
        f"and {sum(training_times):.2f} seconds over six profiles. "
        "LoRA without retrieval took longer than retrieval alone over the recorded requests. There is therefore no observed "
        "latency break-even against retrieval in this run. The timings come from one fixed-order experiment and generation lengths vary by arm.",
        "",
        "## Overall answer quality",
        "",
        "The strict score requires the reference answer in parseable JSON. Complete correct replies also contain "
        "the requested reasoning, observations, and assumptions fields. The field check measures structure. Judging whether "
        "an explanation is accurate or better written requires a separate rubric and independent ratings.",
        "",
        "| Arm | Strictly correct | Valid answer objects | Complete and correct | Constrained choices | Raw exact facts |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, rows in by_arm.items():
        counts = quality_rows(rows)
        lines.append(
            f"| {arm} | {counts['strict']}/{total_cases} | {counts['parsed']}/{total_cases} | "
            f"{counts['complete']}/{total_cases} | {counts['choice_hits']}/{counts['choice_count']} | "
            f"{counts['raw_facts']}/{counts['fact_count']} |"
        )
    lines.extend([
        "",
        "Each strict score gives one point per case. There are 30 unseen-domain choices and six cases apiece for the "
        "featured project, factual recall, temporal adaptation, uncertainty, and arithmetic. Raw exact facts are a post hoc "
        "format diagnostic based on the first quoted answer field.",
        "",
        "| First arm vs second | First only correct | Both agree on correctness | Second only correct |",
        "| --- | ---: | ---: | ---: |",
    ])
    for first, second in (("B", "A"), ("C", "A"), ("C", "W"), ("B", "C"), ("B", "D")):
        result = paired_comparison(cases, first, second)
        lines.append(f"| {first} vs {second} | {result['wins']} | {result['ties']} | {result['losses']} |")
    lines.extend([
        "",
        "| User | Baseline | Retrieval | LoRA | Hybrid | Wrong-user LoRA |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for user in users:
        scores = [sum(row["correct"] for row in by_arm[arm] if row["user_id"] == user) for arm in ARMS]
        lines.append(f"| {user} | " + " | ".join(map(str, scores)) + " |")
    lines.extend([
        "",
        "For this workload, retrieval alone has the highest strict accuracy and lowest measured median request time. "
        "Hybrid yields the same raw facts and paired unseen-domain outcomes as retrieval. Its two additional strict failures "
        "come from malformed factual replies. LoRA without retrieval offers a smaller input and a faster single scoring pass. "
        "Its main quality gains are over the frozen no-history baseline, and its advantage depends on the answer readout.",
        "",
        "### What the answers reveal",
        "",
        "- On user-02's planning-day query, retrieval and hybrid cite the latest dated observation and answer Thursday. "
        "LoRA and the baseline answer Unknown. This checks use of new evidence.",
        "- On the uncertain travel query, retrieval and hybrid use the required Unknown label for all six users. "
        "User-02's LoRA gives a reasonable uncertainty explanation but emits JSON null. This case separates the explanation from contract compliance.",
        "- On the featured project for user-02, every arm picks the cache simulator. Retrieval and hybrid reference "
        "relevant hands-on preferences, yet their explanations fail to resolve the reference trade-off in favor of GPU benchmarking. "
        "See the [raw demo replies](phase5-demo.md) for the wording.",
        "",
        "The comparisons are descriptive. The 60 cases come from six authored profiles, and the ten tasks per profile share information. "
        "A stronger compute claim would require synchronized prefill and decode timers on interleaved trials with matched output budgets. "
        "A broader answer-quality claim would require ratings of support, completeness, and usefulness across varied prompts.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic-v1.json"))
    args = parser.parse_args()
    run = json.loads(args.result.read_text(encoding="utf-8"))
    verify_full_comparison(run, args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(make_report(run), encoding="utf-8")


if __name__ == "__main__":
    main()
