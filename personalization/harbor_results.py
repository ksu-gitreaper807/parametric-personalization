"""Audit and summarize a HarborOps result, without loading the model or CUDA."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from personalization.harbor_checks import assess
from personalization.harbor_patches import InvalidPatch, validate_patch
from personalization.harbor_tasks import PHASES
from personalization.harbor_windows import ARMS, feature_prompt, token_digest


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_windows(result: dict) -> None:
    native = result["native_context_tokens"]
    expected = list(range(1, len(PHASES) + 2))
    archives = result["archives"]
    require(native > 0 and [window["number"] for window in archives] == expected, "Incomplete window archive.")
    digests = {}
    for window in archives:
        require(len(window["tokens"]) == native, "An archived context was not full.")
        digests[window["number"]] = token_digest(window["tokens"])
    fills = result["fills"]
    require(Counter((row["arm"], row["window"]) for row in fills) == Counter(
        (arm, number) for arm in ARMS for number in expected
    ), "The evaluation arms did not consume the same windows.")
    for row in fills:
        require(row["tokens"] == native and row["sha256"] == digests[row["window"]], "Context input mismatch.")

    updates = result["updates"]
    require([write["window"] for write in updates] == expected, "Missing or extra window update.")
    previous = updates[0]["before"]
    for write in updates:
        require(write["before"] == previous and write["after"] != previous, "Broken adapter lineage.")
        require(write["window_sha256"] == digests[write["window"]], "Update used the wrong context.")
        starts, losses = write["sample_starts"], write["losses"]
        size = write["sample_tokens"]
        require(size >= 2 and len(starts) == len(losses) == result["settings"]["update_examples"],
                "Update replay sample count mismatch.")
        require(all(0 <= offset <= native - size for offset in starts) and all(map(isfinite, losses)),
                "Invalid update replay trace.")
        previous = write["after"]
    require(result["fixed_final"] == updates[0]["after"] and result["rolling_final"] == previous,
            "Final adapters do not match their checkpoint lineage.")
    require(result["base_before"] == result["base_after"], "The base weights changed during the experiment.")


def verified_rows(result: dict) -> dict:
    rows = {(row["arm"], row["feature"]): row for row in result["rows"]}
    wanted = {(arm, feature.name) for arm in ARMS for features in PHASES for feature in features}
    require(len(result["rows"]) == len(rows) and rows.keys() == wanted, "Incomplete or duplicated patch generation.")
    sources = {arm: {} for arm in ARMS}
    for phase, features in enumerate(PHASES, start=1):
        for feature in features:
            prompt_hash = sha256(feature_prompt(feature, phase).encode()).hexdigest()
            token_inputs = set()
            for arm in ARMS:
                row = rows[arm, feature.name]
                require((row["phase"], row["module"], row["prompt_sha256"]) == (phase, feature.module, prompt_hash),
                        f"Prompt mismatch for {feature.name} in {arm}.")
                token_inputs.add((row["input_tokens"], row["tokens_sha256"]))
                try:
                    source = validate_patch(feature, row["response"])
                except InvalidPatch as error:
                    require(not row["accepted"] and row["rejection"] == str(error), "Patch rejection mismatch.")
                else:
                    require(row["accepted"] and row["rejection"] is None, "Patch acceptance mismatch.")
                    sources[arm][feature.name] = source
            require(len(token_inputs) == 1, f"Tokenized prompt mismatch for {feature.name}.")
    require(result["release"] == sources, "Recorded application sources differ from the generated patches.")
    for arm, source in sources.items():
        require(assess(source) == result["evaluation"][arm], f"Replayed tests differ for {arm}.")
    return rows


def paired_counts(left: dict, right: dict) -> dict:
    counted = Counter()
    for feature, checks in left.items():
        difference = sum(checks) - sum(right[feature])
        counted["wins" if difference > 0 else "losses" if difference < 0 else "ties"] += 1
    return {name: counted[name] for name in ("wins", "ties", "losses")}


def audit(result: dict) -> dict:
    verify_windows(result)
    rows = verified_rows(result)
    scores = result["evaluation"]
    arm_summary = {}
    for arm in ARMS:
        serving = [row for (name, feature), row in rows.items() if name == arm]
        fills = [row for row in result["fills"] if row["arm"] == arm]
        unit, integration = scores[arm]["unit"], scores[arm]["integration"]
        writes = {"frozen": [], "fixed-lora": result["updates"][:1], "window-lora": result["updates"]}[arm]
        timing = {field: sum(row[field] for row in serving) for field in (
            "input_tokens", "generated_tokens", "inference_seconds", "generation_cuda_seconds",
        )}
        arm_summary[arm] = {
            "accepted_patches": sum(row["accepted"] for row in serving),
            "unit_checks_passed": sum(map(sum, unit.values())),
            "fully_passing_features": sum(map(all, unit.values())),
            "integration_checks_passed": sum(integration.values()),
            "integration_checks": integration,
            "unit_checks_by_milestone": [sum(sum(unit[feature.name]) for feature in group) for group in PHASES],
            "write_count": len(writes), "update_seconds": sum(write["seconds"] for write in writes),
            "archive_prefill_seconds": sum(row["seconds"] for row in fills),
            "archive_tokens": sum(row["tokens"] for row in fills),
            "max_prompt_tokens": max(row["input_tokens"] for row in serving),
            "peak_generation_allocated_bytes": max(row["peak_allocated_bytes"] for row in serving),
            **timing,
        }
    return {
        "native_context_tokens": result["native_context_tokens"], "arms": arm_summary,
        "rolling_vs_frozen": paired_counts(scores["window-lora"]["unit"], scores["frozen"]["unit"]),
        "rolling_vs_fixed": paired_counts(scores["window-lora"]["unit"], scores["fixed-lora"]["unit"]),
        "fixed_vs_frozen": paired_counts(scores["fixed-lora"]["unit"], scores["frozen"]["unit"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.result.read_text(encoding="utf-8"))), indent=2))


if __name__ == "__main__":
    main()
