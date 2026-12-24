"""Audit the public-contract repair continuation and recompute cumulative cost."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from personalization.harbor_checks import assess
from personalization.harbor_contract_probes import contract_feedback, count_passed, revision_prompt
from personalization.harbor_followup_checks import assess_fresh
from personalization.harbor_memory import ARMS, PLAYBOOK, feature_prompt
from personalization.harbor_patches import InvalidPatch, validate_patch
from personalization.harbor_results import require
from personalization.harbor_tasks import PHASES


def comparable(outcomes: list[dict]) -> list[tuple]:
    return [(outcome["call"], outcome["expected"], outcome["passed"]) for outcome in outcomes]


def replay(result: dict, baseline: dict) -> dict:
    sources = {arm: base.copy() for arm, base in baseline["release"].items()}
    rows = {(row["arm"], row["feature"]): row for row in result["rows"]}
    wanted = {(arm, feature.name) for arm in ARMS for features in PHASES for feature in features}
    require(rows.keys() == wanted and len(rows) == len(result["rows"]), "Incomplete public repair coverage.")
    for features in PHASES:
        for feature in features:
            for arm in ARMS:
                row = rows[arm, feature.name]
                previous = sources[arm].get(feature.name)
                outcomes = contract_feedback(feature.name, previous)
                require(comparable(outcomes) == comparable(row["initial_outcomes"]), "Initial contract outcomes differ.")
                lesson = next((item for item in PLAYBOOK if item.module == feature.module), None) if arm == "retrieval" else None
                for attempt in row["attempts"]:
                    require(count_passed(outcomes) < len(outcomes), "Unnecessary repair after satisfying the public contract.")
                    prompt = revision_prompt(feature_prompt(feature, lesson), outcomes)
                    require(attempt["prompt_sha256"] == sha256(prompt.encode()).hexdigest(), "Repair prompt hash differs.")
                    try:
                        candidate = validate_patch(feature, attempt["response"])
                    except InvalidPatch as error:
                        candidate, rejection = None, str(error)
                    else:
                        rejection = None
                    checked = contract_feedback(feature.name, candidate)
                    require(candidate == attempt["candidate"] and rejection == attempt["rejection"]
                            and comparable(checked) == comparable(attempt["public_outcomes"]), "Repair attempt did not replay.")
                    if count_passed(checked) > count_passed(outcomes):
                        previous, outcomes = candidate, checked
                cap = result["repair_budget"]
                require(len(row["attempts"]) <= cap and (len(row["attempts"]) == cap or count_passed(outcomes) == len(outcomes)),
                        "Invalid repair budget or stopping rule.")
                require(previous == row["source"] and comparable(outcomes) == comparable(row["final_outcomes"]),
                        "Final repair selection did not replay.")
                if previous:
                    sources[arm][feature.name] = previous
    require(sources == result["release"], "Reassembled app differs from the evaluated release.")
    return sources


def audit(result: dict, raw_baseline: bytes, adapter: Path | None = None) -> dict:
    require(result["baseline_sha256"] == sha256(raw_baseline).hexdigest(), "The baseline record differs from the repair input.")
    if adapter:
        require(sha256(adapter.read_bytes()).hexdigest() == result["adapter_sha256"], "Unexpected adapter checkpoint.")
    baseline = json.loads(raw_baseline)
    require(result["base_before"] == result["base_after"] == baseline["base_before"], "Unexpected backbone change.")
    releases = replay(result, baseline)
    comparisons = {}
    for arm, release in releases.items():
        evaluation = {**assess(release), "fresh": assess_fresh(release), "confirmation": assess_fresh(release, confirmation=True)}
        require(evaluation == result["evaluation"][arm], "Private release scores did not reproduce.")
        original = [attempt for row in baseline["rows"] if row["arm"] == arm for attempt in row["attempts"]]
        rows = [row for row in result["rows"] if row["arm"] == arm]
        repairs = [attempt for row in rows for attempt in row["attempts"]]
        responses = original + repairs
        setup = sum(row["seconds"] for data in (baseline, result) for row in data["merges"] if row["arm"] == arm)
        serving = sum(reply["inference_seconds"] for reply in responses) + sum(reply["check_seconds"] for reply in original)
        serving += sum(row["check_seconds"] for row in rows) + setup
        comparisons[arm] = {"repair_attempts": len(repairs), "full_public_contracts": sum(
            count_passed(row["final_outcomes"]) == len(row["final_outcomes"]) for row in rows
        ), "unit_passes": sum(map(sum, evaluation["unit"].values())), "complete_features": sum(map(all, evaluation["unit"].values())),
            "integration_passes": sum(evaluation["integration"].values()), "fresh_passes": sum(evaluation["fresh"].values()),
            "confirmation_passes": sum(evaluation["confirmation"].values()),
            "integration": evaluation["integration"], "fresh": evaluation["fresh"], "confirmation": evaluation["confirmation"],
            "input_tokens": sum(reply["input_tokens"] for reply in responses),
            "max_input_tokens": max(reply["input_tokens"] for reply in responses),
            "output_tokens": sum(reply["generated_tokens"] for reply in responses), "serving_seconds": serving}
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.result.read_text(encoding="utf-8")), args.baseline.read_bytes(), args.adapter), indent=2))


if __name__ == "__main__":
    main()
