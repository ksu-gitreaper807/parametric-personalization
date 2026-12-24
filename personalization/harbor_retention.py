"""Fit and compare write gates on observed maintenance and later retention outcomes."""

from dataclasses import asdict
from math import log1p
import random

import torch

from personalization.harbor_memory import Lesson
from personalization.outcome_gate import OutcomeEpisode, calibrate_gate, fit_gate
from personalization.write_policy import WriteHistory


def encode(records: tuple[Lesson, ...]) -> WriteHistory:
    return WriteHistory(tuple(item.key for item in records), torch.tensor([
        [*(log1p(uses) / log1p(16) for uses in item.uses_by_release),
         *item.checks_by_release, min(item.rollback_count, 2) / 2]
        for item in records
    ], dtype=torch.float32))


def earlier_releases(seed: int, count: int) -> list[OutcomeEpisode]:
    """Synthetic histories pair a future-surviving record with same-topic alternatives."""
    rng = random.Random(seed)
    episodes = []
    for snapshot in range(count):
        entries = []
        for area in range(8):
            topic, prefix = f"module-{area}", f"release-{snapshot}-{area}"
            active = Lesson(prefix + "-retained", topic, "", tuple(rng.randint(1, 12) for _ in range(3)),
                            (rng.choice((0, 1, 1)), 1, 1), 0)
            draft = Lesson(prefix + "-temporary", topic, "", (0, rng.choice((0, 1)), rng.randint(5, 16)),
                           (0, 0, 1), rng.choice((0, 0, 1)))
            stale = Lesson(prefix + "-stale", topic, "", (rng.randint(5, 16), rng.randint(1, 9), rng.randint(0, 5)),
                           (1, rng.choice((0, 1)), 0), rng.choice((0, 1, 2)))
            entries.extend(((active, 1.0), (draft, 0.0), (stale, 0.0)))
        rng.shuffle(entries)
        records = tuple(item[0] for item in entries)
        labels = [item[1] for item in entries]
        contrasts = tuple((index, tuple(i for i, candidate in enumerate(records)
                                        if candidate.module == record.module and labels[i] == 0))
                          for index, record in enumerate(records) if labels[index])
        episodes.append(OutcomeEpisode(encode(records), torch.tensor(labels), contrasts))
    return episodes


def grouped_selection(gate, records: tuple[Lesson, ...]) -> tuple[list[Lesson], dict]:
    """Use at most one write per module and abstain below the calibrated threshold."""
    with torch.no_grad():
        logits = gate(encode(records)).tolist()
    scores = {item.key: score for item, score in zip(records, logits, strict=True)}
    groups = dict.fromkeys(item.module for item in records)
    chosen = [max((item for item in records if item.module == module), key=lambda item: scores[item.key])
              for module in groups]
    return [item for item in chosen if scores[item.key] >= gate.threshold], scores


def choose_lessons(records: tuple[Lesson, ...], settings: dict) -> tuple[list[Lesson], dict]:
    training = earlier_releases(settings["seed"] + 1, 24)
    development = earlier_releases(settings["seed"] + 2, 8)
    runs, chosen = {}, []
    for name, info_nce in (("bce", False), ("infonce", True)):
        gate, training_log = fit_gate(training, settings, use_infonce=info_nce)
        calibrate_gate(gate, development)
        selected, scores = grouped_selection(gate, records)
        runs[name] = {**training_log, "threshold": gate.threshold, "scores": scores,
                      "selected": [item.key for item in selected]}
        if info_nce:
            chosen = selected
    return chosen, {"history": [asdict(item) for item in records], "policies": runs,
                    "training_histories": len(training), "development_histories": len(development)}
