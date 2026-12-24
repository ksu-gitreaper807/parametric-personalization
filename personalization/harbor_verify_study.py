"""Continue the three HarborOps releases with equal public contract repair budgets."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from personalization.adapters import frozen_snapshot
from personalization.experiment import generate, hardware, record
from personalization.harbor_checks import assess
from personalization.harbor_contract_probes import contract_feedback, count_passed, revision_prompt
from personalization.harbor_followup_checks import assess_fresh
from personalization.harbor_memory import ARMS, PLAYBOOK, feature_prompt
from personalization.harbor_patches import InvalidPatch, validate_patch
from personalization.harbor_selective import CODE_CLOSE, CODE_OPEN
from personalization.harbor_tasks import PHASES
from personalization.hypernetwork import load_generated, projection_layout
from personalization.literal_writer import merged_weights
from personalization.model import ModelConfig, load_base


ATTEMPTS_PER_FEATURE = 4


def revise(model, tokenizer, device, config, feature, lesson, source, seed: int) -> dict:
    started = perf_counter()
    initial = contract_feedback(feature.name, source)
    check_seconds = perf_counter() - started
    strongest, attempts = initial, []
    for trial in range(ATTEMPTS_PER_FEATURE):
        if count_passed(strongest) == len(strongest):
            break
        prompt = revision_prompt(feature_prompt(feature, lesson), strongest)
        torch.manual_seed(seed + trial)
        result = generate(model, tokenizer, device, prompt, config.max_new_tokens, measure_cuda=True,
                          assistant_prefix=CODE_OPEN, stop_strings=(CODE_CLOSE,),
                          temperature=0.45 if trial else None)
        started = perf_counter()
        try:
            candidate = validate_patch(feature, result["response"])
        except InvalidPatch as error:
            candidate, rejection = None, str(error)
        else:
            rejection = None
        outcomes = contract_feedback(feature.name, candidate)
        check_seconds += perf_counter() - started
        attempts.append({**result, "prompt_sha256": sha256(prompt.encode()).hexdigest(), "candidate": candidate,
                         "rejection": rejection, "public_outcomes": outcomes})
        if count_passed(outcomes) > count_passed(strongest):
            source, strongest = candidate, outcomes
    return {"feature": feature.name, "module": feature.module, "initial_outcomes": initial,
            "attempts": attempts, "final_outcomes": strongest, "source": source, "check_seconds": check_seconds}


def run(raw: Path, checkpoint: Path, output: Path) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("HarborOps contract repair requires CUDA.")
    baseline_bytes = raw.read_bytes()
    baseline = json.loads(baseline_bytes)
    settings, config = baseline["settings"], ModelConfig(**baseline["model"])
    device = torch.device("cuda:0")
    model, tokenizer = load_base(config, device)
    original = frozen_snapshot(model)
    if original != baseline["base_before"]:
        raise RuntimeError("The continuation loaded a different backbone.")
    layout = projection_layout(model, settings["target_modules"])
    factors = load_generated(checkpoint, layout, settings["rank"], device)
    lessons = {item.module: item for item in PLAYBOOK}
    sources = {arm: release.copy() for arm, release in baseline["release"].items()}
    rows, merges = [], []
    for phase, features in enumerate(PHASES, start=1):
        order = list(ARMS)
        random.Random(settings["seed"] + phase + 22).shuffle(order)
        for arm in order:
            torch.cuda.synchronize(device)
            started = perf_counter()
            merge = merged_weights(model, factors, settings["alpha"] / settings["rank"]) if arm == "selective-short" else nullcontext()
            with merge:
                torch.cuda.synchronize(device)
                merges.append({"arm": arm, "phase": phase, "seconds": perf_counter() - started if arm == "selective-short" else 0.0})
                for index, feature in enumerate(features):
                    lesson = lessons[feature.module] if arm == "retrieval" else None
                    row = revise(model, tokenizer, device, config, feature, lesson, sources[arm].get(feature.name),
                                 settings["seed"] + 100 * phase + 5 * index)
                    rows.append(dict(row, arm=arm, phase=phase))
                    if source := row["source"]:
                        sources[arm][feature.name] = source
            print(f"Contract repair milestone {phase}, {arm}, {len(sources[arm])} available functions", flush=True)
            record(output / "progress.json", {"rows": rows, "merges": merges, "release": sources})
    after = frozen_snapshot(model)
    if original != after:
        raise RuntimeError("The base weights changed during public repair.")
    return {"experiment": "harbor-contract-repair-v1", "model": baseline["model"], "environment": hardware(device),
            "baseline_sha256": sha256(baseline_bytes).hexdigest(), "base_before": original, "base_after": after,
            "adapter_sha256": sha256(checkpoint.read_bytes()).hexdigest(), "repair_budget": ATTEMPTS_PER_FEATURE,
            "rows": rows, "merges": merges, "release": sources,
            "evaluation": {arm: {**assess(release), "fresh": assess_fresh(release),
                                 "confirmation": assess_fresh(release, confirmation=True)} for arm, release in sources.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    record(args.output_dir / "result.json", run(args.baseline, args.checkpoint, args.output_dir))


if __name__ == "__main__":
    main()
