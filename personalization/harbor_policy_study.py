"""Check whether short-prompt code tracks rules that live only in the selected adapter."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from personalization.adapters import frozen_snapshot
from personalization.experiment import generate, hardware, read_json, record
from personalization.harbor_patches import InvalidPatch, validate_patch
from personalization.harbor_policy import CONTRACTS, POLICIES, evaluate, policy_records, request_for, unchanged_patches
from personalization.harbor_retention import choose_lessons
from personalization.harbor_selective import CODE_CLOSE, CODE_OPEN, train_adapter
from personalization.harbor_tasks import FEATURES
from personalization.literal_writer import merged_weights
from personalization.model import ModelConfig, load_base


def generate_patches(model, tokenizer, device, max_tokens, policy=None) -> dict:
    rows, patches = [], {}
    for feature in FEATURES:
        if feature.name not in CONTRACTS:
            continue
        prompt = request_for(feature.name, policy)
        row = generate(model, tokenizer, device, prompt, max_tokens, measure_cuda=True,
                       assistant_prefix=CODE_OPEN, stop_strings=(CODE_CLOSE,))
        try:
            patches[feature.name] = validate_patch(feature, row["response"])
        except InvalidPatch as error:
            rejection = str(error)
        else:
            rejection = None
        rows.append({"feature": feature.name, "prompt": prompt, "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                     "rejected": rejection, **row})
    return {"rows": rows, "patches": patches}


def run(config: ModelConfig, settings: dict, output: Path) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("The policy benchmark requires CUDA.")
    device = torch.device("cuda:0")
    model, tokenizer = load_base(config, device)
    before = frozen_snapshot(model)
    unchanged = unchanged_patches()
    short = generate_patches(model, tokenizer, device, config.max_new_tokens)
    variants = {}
    for policy in POLICIES:
        print(f"Checking the {policy.name} deployment", flush=True)
        retrieved = generate_patches(model, tokenizer, device, config.max_new_tokens, policy)
        selected, gate = choose_lessons(policy_records(policy), settings)
        writer, training = train_adapter(model, tokenizer, device, getattr(torch, config.dtype), selected, settings,
                                         output / f"{policy.name}.safetensors")
        torch.cuda.synchronize(device)
        started = perf_counter()
        with merged_weights(model, writer.factors(), settings["alpha"] / settings["rank"]):
            torch.cuda.synchronize(device)
            merge_seconds = perf_counter() - started
            adapted = generate_patches(model, tokenizer, device, config.max_new_tokens)
        variants[policy.name] = {"retrieval": retrieved, "selective-short": adapted, "training": training,
                                "merge_seconds": merge_seconds, "gate": gate}
    after = frozen_snapshot(model)
    if before != after:
        raise RuntimeError("The base weights changed during the policy comparison.")
    evaluations = {}
    for policy, alternate in (POLICIES, POLICIES[::-1]):
        current = variants[policy.name]
        arms = {"retrieval": current["retrieval"], "selective-short": current["selective-short"],
                "frozen-short": short, "swapped-short": variants[alternate.name]["selective-short"]}
        evaluations[policy.name] = {arm: evaluate({**unchanged, **choice["patches"]}, policy)
                                    for arm, choice in arms.items()}
    return {"experiment": "harbor-policy-v1", "model": asdict(config), "settings": settings,
            "policies": [asdict(policy) for policy in POLICIES], "environment": hardware(device),
            "base_before": before, "base_after": after, "frozen-short": short, "variants": variants,
            "evaluation": evaluations}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-coder-t4.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/harbor-selective.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = run(ModelConfig.read(args.model), read_json(args.config), args.output_dir)
    record(args.output_dir / "result.json", result)


if __name__ == "__main__":
    main()
