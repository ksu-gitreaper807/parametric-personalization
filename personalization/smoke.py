"""Verify frozen model inference and record a CUDA feasibility measurement."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import torch

from personalization.model import ModelConfig, chat_input, load_base


PROMPT = "In one sentence, explain why a larger CPU cache can reduce memory stalls."


def run(config: ModelConfig) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a GPU runtime in Colab and retry.")
    if config.dtype == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This GPU has no native BF16 support. Use the FP16 T4 configuration.")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    model, tokenizer = load_base(config, device)
    torch.cuda.synchronize(device)
    load_seconds = perf_counter() - started
    load_peak = torch.cuda.max_memory_allocated(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if trainable_count or model.training:
        raise RuntimeError("The baseline must be frozen and in evaluation mode.")

    inputs = chat_input(tokenizer, PROMPT, device)
    input_tokens = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        model.generate(**inputs, max_new_tokens=4, do_sample=False)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        result = model.generate(**inputs, max_new_tokens=config.max_new_tokens, do_sample=False)
        torch.cuda.synchronize(device)
        inference_seconds = perf_counter() - started
    generated = result[0, input_tokens:]
    response = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if not response:
        raise RuntimeError("The model produced no visible response.")

    return {
        "experiment": "phase-1-frozen-inference",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": asdict(config),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "accelerate": version("accelerate"),
            "cuda": torch.version.cuda,
            "gpu": properties.name,
            "gpu_total_bytes": properties.total_memory,
        },
        "parameters": parameter_count,
        "trainable_parameters": trainable_count,
        "prompt": PROMPT,
        "response": response,
        "context_window_tokens": model.config.max_position_embeddings,
        "input_tokens": input_tokens,
        "generated_tokens": generated.numel(),
        "load_seconds_including_cache_access": load_seconds,
        "load_peak_allocated_bytes": load_peak,
        "warmup_max_new_tokens": 4,
        "generation_seconds_after_warmup": inference_seconds,
        "generation_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "generation_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/qwen-t4.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(ModelConfig.read(args.config))
    except torch.cuda.OutOfMemoryError as error:
        parser.exit(1, f"CUDA out of memory. Restart the runtime or select a smaller checkpoint: {error}\n")
    serialized = json.dumps(result, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
