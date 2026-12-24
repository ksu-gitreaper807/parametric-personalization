"""Classification and execution metrics for matched action requests."""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import product


@dataclass(frozen=True)
class Arm:
    name: str
    budget: int
    strength: float = 0.0
    beta: float = 0.0
    route: str = "joint"
    retrieval_scope: str = "always"

    @property
    def family(self) -> str:
        if self.strength == 0:
            return "retrieval" if self.budget else "frozen"
        return "hybrid" if self.budget else "lora"

    def retrieval_budget(self, concept: str, supported: set[str]) -> int:
        return 0 if self.retrieval_scope == "missing" and concept in supported else self.budget


def grid(settings: dict) -> list[Arm]:
    baselines = [Arm("frozen", 0), Arm("retrieval-full", 6)]
    baselines += [Arm(f"retrieval-{budget}", budget) for budget in settings["budgets"] if budget]
    adapted = [
        Arm(f"{route}-s{strength}-b{beta}-k{budget}", budget, strength, beta, route)
        for strength, beta, budget, route in product(settings["strengths"], settings["betas"],
                                                      settings["budgets"], settings["routes"])
    ]
    fallbacks = [replace(arm, name=f"{arm.name}-fallback", retrieval_scope="missing")
                 for arm in adapted if arm.budget] if settings.get("sweep_fallback") else []
    return baselines + adapted + fallbacks


def classification(rows: list[dict], labels: list[str] | None = None) -> dict:
    if not rows:
        raise ValueError("Classification requires at least one decision.")
    observed = {row[key] for row in rows for key in ("expected_role", "predicted_role")}
    if labels is None:
        labels = sorted(observed)
    elif not observed <= set(labels) or len(set(labels)) != len(labels):
        raise ValueError("Confusion labels must be unique and cover every observed role.")
    counts = Counter((row["expected_role"], row["predicted_role"]) for row in rows)
    by_class = {}
    for label in labels:
        true_positive = counts[label, label]
        support = sum(counts[label, column] for column in labels)
        predicted = sum(counts[row, label] for row in labels)
        by_class[label] = {
            "support": support, "precision": true_positive / predicted if predicted else 0.0,
            "recall": true_positive / support if support else 0.0,
            "f1": 2 * true_positive / (support + predicted) if support + predicted else 0.0,
        }
    supported = [row["f1"] for row in by_class.values() if row["support"]]
    return {
        "labels": labels, "confusion": [[counts[expected, predicted] for predicted in labels] for expected in labels],
        "by_class": by_class, "macro_f1": sum(supported) / len(supported),
        "micro_f1": sum(counts[label, label] for label in labels) / len(rows),
        "verified": sum(row["verified"] for row in rows),
        "gpu_seconds": sum(row["gpu_seconds"] for row in rows),
        "request_seconds": sum(row["request_seconds"] for row in rows),
        "input_tokens": sum(row["input_tokens"] for row in rows),
    }


def joint_gate(candidate: dict, reference: dict) -> tuple[bool, bool, bool]:
    return (
        candidate["macro_f1"] > reference["macro_f1"] and candidate["verified"] > reference["verified"],
        candidate["gpu_seconds"] < reference["gpu_seconds"] and candidate["request_seconds"] < reference["request_seconds"],
        candidate["input_tokens"] < reference["input_tokens"],
    )


def select_arms(candidates: list[Arm], development: list[dict]) -> tuple[list[Arm], dict]:
    results = {arm.name: classification([row for row in development if row["arm"] == arm.name]) for arm in candidates}
    full = results["retrieval-full"]

    def quality(arm: Arm) -> tuple:
        result = results[arm.name]
        return result["macro_f1"], result["verified"], -result["request_seconds"], -result["input_tokens"]

    compact = max((arm for arm in candidates if arm.family == "retrieval" and arm.budget < 6), key=quality)
    comparators = (full, results[compact.name])

    def choose(arm: Arm) -> tuple:
        result = results[arm.name]
        passes = all(all(joint_gate(result, reference)) for reference in comparators)
        return passes, *quality(arm)

    serving = [Arm("frozen", 0), Arm("retrieval-full", 6), replace(compact, name="retrieval-compact")]
    selections = {"retrieval-compact": compact.name}
    for family in ("lora", "hybrid"):
        winner = max((arm for arm in candidates if arm.family == family and arm.beta > 0), key=choose)
        selections[family] = winner.name
        serving.extend([replace(winner, name=family), replace(winner, name=f"{family}-flat", beta=0.0)])
    return serving, {"selected": selections, "grid": results}
