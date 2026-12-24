"""Shared held-out prompt, response parser, and metric aggregation."""

from collections import defaultdict
import json
import re
from typing import Any


def evaluation_prompt(task: dict, memory: str = "") -> str:
    """Render model-visible fields only. All conditions use this query format."""
    instructions = (
        "Answer the query below. Return a JSON object with keys answer, reasoning, observations, and assumptions. "
        "For listed options, use only the option letter as answer. Use Unknown when a personal fact cannot be inferred. "
        "Keep each explanation field brief. State which observations you relied on and flag any assumptions or uncertainties."
    )
    history = f"\n\nHistorical records for this person:\n{memory}" if memory else ""
    return f"{instructions}{history}\n\nQuery:\n{task['prompt']}"


def parse_response(text: str) -> dict[str, Any]:
    """Extract the first JSON object with a scalar answer."""
    decoder = json.JSONDecoder()
    for brace in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[brace.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and type(value.get("answer")) in (str, int):
            return value
    return {}


def normalize(answer: str) -> str:
    return " ".join(answer.casefold().strip().rstrip(".").split())


def score_response(task: dict, text: str) -> dict:
    parsed = parse_response(text)
    answer = normalize(str(parsed["answer"])) if parsed else None
    structured = all(isinstance(parsed.get(key), (str, list)) for key in ("reasoning", "observations", "assumptions"))
    return {
        "answer": answer,
        "expected": task["answer"],
        "metric": task["metric"],
        "correct": answer == normalize(task["answer"]),
        "parsed": bool(parsed),
        "fields_present": structured,
    }


def aggregate(rows: list[dict]) -> dict:
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["metric"]].append(row)
    return {
        metric: {
            "count": len(scores),
            "correct": sum(score["correct"] for score in scores),
            "accuracy": sum(score["correct"] for score in scores) / len(scores),
            "parse_failures": sum(not score["parsed"] for score in scores),
            "missing_explanation_fields": sum(not score["fields_present"] for score in scores),
        }
        for metric, scores in sorted(buckets.items())
    }
