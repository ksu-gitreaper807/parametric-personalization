"""Matched-prompt application development with native-window continual LoRA."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter

import torch

from personalization.adapters import frozen_snapshot
from personalization.experiment import generate, hardware, read_json, record
from personalization.harbor_checks import assess
from personalization.harbor_patches import InvalidPatch, validate_patch
from personalization.harbor_tasks import PHASES
from personalization.harbor_windows import ARMS, ContextWindows, FullWindow, feature_prompt, token_digest, transcript
from personalization.hypernetwork import projection_layout, save_generated, use_generated_adapter
from personalization.literal_writer import LiteralWriter, merged_weights
from personalization.model import ModelConfig, chat_input, load_base


def archive_windows(tokenizer, capacity: int, how_many: int) -> list[FullWindow]:
    accumulator = ContextWindows(capacity)
    windows = []
    for text in transcript():
        windows.extend(accumulator.ingest(tokenizer.encode(text, add_special_tokens=False)))
        if len(windows) == how_many:
            return windows
    raise RuntimeError("The shared transcript ended before reaching the required windows.")


@torch.inference_mode()
def prefill(model, device: torch.device, window: FullWindow, chunk_size: int) -> dict:
    full = torch.tensor([window.tokens], dtype=torch.long, device=device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    cache = None
    for start in range(0, full.shape[1], chunk_size):
        result = model(input_ids=full[:, start:start + chunk_size], past_key_values=cache,
                       use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
    torch.cuda.synchronize(device)
    observed = int(cache.get_seq_length())
    if observed != full.shape[1]:
        raise RuntimeError(f"Cache reached {observed} rather than {full.shape[1]} actual context tokens.")
    return {"window": window.number, "tokens": observed, "sha256": window.digest,
            "seconds": perf_counter() - started, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)}


def writer_digest(writer: LiteralWriter) -> str:
    hasher = sha256()
    for tensor in writer.state_dict().values():
        hasher.update(memoryview(tensor.contiguous().cpu().numpy()))
    return hasher.hexdigest()


def update_window(model, writer, device, dtype, window: FullWindow, settings, scale: float, path: Path) -> dict:
    before = writer_digest(writer)
    sample_size = settings["update_sequence_tokens"]
    starts = [int(number * (len(window.tokens) - sample_size) / max(1, settings["update_examples"] - 1))
              for number in range(settings["update_examples"])]
    if sample_size < 2 or len(window.tokens) < sample_size or not starts:
        raise ValueError("Each write needs a nonempty archive and valid replay slices.")
    optimizer = torch.optim.AdamW(writer.parameters(), lr=settings["learning_rate"], weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    losses = []
    torch.cuda.synchronize(device)
    started = perf_counter()
    for start in starts:
        sample = torch.tensor([window.tokens[start:start + sample_size]], device=device)
        optimizer.zero_grad(set_to_none=True)
        with use_generated_adapter(model, writer.factors(), scale), torch.autocast(
            "cuda", dtype=dtype, enabled=dtype != torch.float32,
        ):
            loss = model(input_ids=sample, labels=sample, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("The context write produced a non-finite loss.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.detach().item())
    torch.cuda.synchronize(device)
    seconds = perf_counter() - started
    after = writer_digest(writer)
    if before == after:
        raise RuntimeError("A full-window write left its LoRA parameters unchanged.")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_generated(path, writer.factors())
    return {
        "window": window.number, "window_sha256": window.digest, "before": before, "after": after,
        "seconds": seconds, "losses": losses, "sample_starts": starts, "sample_tokens": sample_size,
        "adapter_bytes": path.stat().st_size,
    }


def merged_for(model, writer, scale: float):
    return nullcontext() if writer is None else merged_weights(model, writer.factors(), scale)


def generate_phase(model, tokenizer, device, writer, scale, settings, phase: int, tasks, arm: str, output: Path) -> tuple:
    rows, sources = [], {}
    with merged_for(model, writer, scale):
        for feature in tasks:
            prompt = feature_prompt(feature, phase)
            ids = chat_input(tokenizer, prompt, device)["input_ids"][0].tolist()
            result = generate(model, tokenizer, device, prompt, settings["max_new_tokens"], measure_cuda=True)
            if result["input_tokens"] != len(ids):
                raise RuntimeError("Prompt token count changed between planning and serving.")
            try:
                source = validate_patch(feature, result["response"])
            except InvalidPatch as error:
                accepted, reason = False, str(error)
            else:
                accepted, reason = True, None
                sources[feature.name] = source
                path = output / "releases" / arm / feature.module / f"{feature.name}.py"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source, encoding="utf-8")
            rows.append({"arm": arm, "phase": phase, "module": feature.module, "feature": feature.name,
                         "prompt_sha256": sha256(prompt.encode()).hexdigest(), "tokens_sha256": token_digest(ids),
                         "accepted": accepted, "rejection": reason, **result})
    return rows, sources


def run(model_config, settings, output: Path) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("The HarborOps comparison requires a CUDA GPU.")
    if settings["prefill_chunk"] < 1 or settings["rank"] < 1 or settings["update_examples"] < 1:
        raise ValueError("Chunk, rank, and update step sizes must be positive.")
    device = torch.device("cuda:0")
    dtype = getattr(torch, model_config.dtype)
    model, tokenizer = load_base(model_config, device)
    native = model.config.max_position_embeddings
    windows = archive_windows(tokenizer, native, 1 + len(PHASES))
    original = frozen_snapshot(model)
    layout = projection_layout(model, settings["target_modules"])
    torch.manual_seed(settings["seed"])
    fixed = LiteralWriter(layout, settings["rank"]).to(device)
    scale = settings["alpha"] / settings["rank"]
    warmup = [dict(prefill(model, device, windows[0], settings["prefill_chunk"]), arm=arm) for arm in ARMS]
    initial = update_window(model, fixed, device, dtype, windows[0], settings, scale, output / "fixed.safetensors")
    rolling = deepcopy(fixed)
    writers = {"frozen": None, "fixed-lora": fixed, "window-lora": rolling}
    updates, rows, frames = [initial], [], list(warmup)
    release = {arm: {} for arm in ARMS}
    for phase, (window, tasks) in enumerate(zip(windows[1:], PHASES, strict=True), start=1):
        order = list(ARMS)
        random.Random(settings["seed"] + phase).shuffle(order)
        for arm in order:
            with merged_for(model, writers[arm], scale):
                frames.append(dict(prefill(model, device, window, settings["prefill_chunk"]), arm=arm))
            if arm == "window-lora":
                updates.append(update_window(model, rolling, device, dtype, window, settings, scale,
                                             output / f"window-{window.number}.safetensors"))
            generated, sources = generate_phase(model, tokenizer, device, writers[arm], scale, settings,
                                                phase, tasks, arm, output)
            rows.extend(generated)
            release[arm].update(sources)
            print(f"Milestone {phase} {arm}: {len(sources)}/{len(tasks)} compiled features", flush=True)
        record(output / f"milestone-{phase}.json", {"rows": rows, "fills": frames, "updates": updates})
    after = frozen_snapshot(model)
    if original != after:
        raise RuntimeError("The backbone changed.")
    return {
        "experiment": "harbor-application-native-context-v1", "model": asdict(model_config),
        "environment": hardware(device), "settings": settings, "native_context_tokens": native,
        "base_before": original, "base_after": after, "fixed_final": writer_digest(fixed),
        "rolling_final": writer_digest(rolling), "archives": [asdict(window) for window in windows],
        "fills": frames, "updates": updates, "rows": rows, "release": release,
        "evaluation": {arm: assess(release[arm]) for arm in ARMS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/qwen-t4.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/harbor-holdout.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = run(ModelConfig.read(args.model), read_json(args.config), args.output_dir)
    record(args.output_dir / "result.json", result)


if __name__ == "__main__":
    main()
