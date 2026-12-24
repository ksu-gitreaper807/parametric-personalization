"""Verify the application policy swap and summarize the outcomes."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from personalization.harbor_patches import InvalidPatch, validate_patch
from personalization.harbor_policy import CONTRACTS, POLICIES, evaluate, request_for, unchanged_patches
from personalization.harbor_results import require
from personalization.harbor_tasks import FEATURES


def verify_choice(choice: dict, policy=None) -> None:
    features = {item.name: item for item in FEATURES}
    replay = {}
    require(sorted(row["feature"] for row in choice["rows"]) == sorted(CONTRACTS), "Missing policy task.")
    for row in choice["rows"]:
        name = row["feature"]
        expected = request_for(name, policy)
        require(row["prompt"] == expected and row["prompt_sha256"] == sha256(expected.encode()).hexdigest(),
                "Policy prompt drifted from protocol.")
        try:
            patch = validate_patch(features[name], row["response"])
        except InvalidPatch as error:
            require(str(error) == row["rejected"], "Policy patch rejection differed.")
        else:
            require(row["rejected"] is None, "Policy response parsed despite rejection.")
            replay[name] = patch
    require(replay == choice["patches"], "The release used different code from the model response.")


def audit(result: dict) -> dict:
    require(result["base_before"] == result["base_after"], "The base weights changed during the policy experiment.")
    require([asdict(policy) for policy in POLICIES] == result["policies"], "Unexpected deployment policies.")
    short = result["frozen-short"]
    verify_choice(short)
    unchanged, variants = unchanged_patches(), result["variants"]
    by_policy = {}
    for policy, opposite in (POLICIES, POLICIES[::-1]):
        variant = variants[policy.name]
        learned = variant["training"]
        require(learned["before"] != learned["after"] and len(learned["losses"]) == result["settings"]["write_steps"]
                and all(map(isfinite, learned["losses"])), "Incomplete policy adapter training.")
        verify_choice(variant["retrieval"], policy)
        verify_choice(variant["selective-short"])
        arms = {"retrieval": variant["retrieval"], "frozen-short": short,
                "selective-short": variant["selective-short"], "swapped-short": variants[opposite.name]["selective-short"]}
        for arm in ("selective-short", "swapped-short"):
            require([row["input_tokens"] for row in arms[arm]["rows"]] == [row["input_tokens"] for row in short["rows"]],
                    "Short policy arms used different prompt lengths.")
        scores = {}
        for name, choice in arms.items():
            row = evaluate({**unchanged, **choice["patches"]}, policy)
            require(row == result["evaluation"][policy.name][name], "Policy release outcomes did not replay.")
            scores[name] = {"unit_passes": sum(map(sum, row["units"].values())),
                            "per_feature": {feature: sum(cases) for feature, cases in row["units"].items()},
                            "integration_passes": sum(row["integration"]),
                            "input_tokens": sum(item["input_tokens"] for item in choice["rows"]),
                            "cuda_generation_seconds": sum(item["generation_cuda_seconds"] for item in choice["rows"])}
        by_policy[policy.name] = scores
    return by_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.result.read_text(encoding="utf-8"))), indent=2))


if __name__ == "__main__":
    main()
