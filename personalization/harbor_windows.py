"""Count complete context windows and provide the matched HarborOps transcript."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import count
import json
from pathlib import Path

from personalization.harbor_tasks import FEATURES, Feature


ARMS = ("frozen", "fixed-lora", "window-lora")


def token_digest(tokens: list[int]) -> str:
    return sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class FullWindow:
    number: int
    tokens: list[int]

    @property
    def digest(self) -> str:
        return token_digest(self.tokens)


class ContextWindows:
    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("Context capacity must be positive.")
        self.capacity = capacity
        self.pending = []
        self.emitted = 0

    def ingest(self, tokens: list[int]) -> list[FullWindow]:
        windows = []
        position = 0
        while position < len(tokens):
            taken = min(self.capacity - len(self.pending), len(tokens) - position)
            self.pending.extend(tokens[position:position + taken])
            position += taken
            if len(self.pending) == self.capacity:
                self.emitted += 1
                windows.append(FullWindow(self.emitted, self.pending))
                self.pending = []
        return windows


RULES = (
    "Keep money in integer cents and time in integer minutes.",
    "Preserve reference identifiers, including punctuation already supplied by the operator.",
    "Use deterministic tie-breaks for equivalent choices.",
    "Respect transactional stock and event idempotency.",
    "Unknown or absent data stays distinct from zero.",
    "Keep signed ledger totals and an explicit empty-result representation.",
    "Do not mutate caller-owned lists or dictionaries.",
    "Reuse the declared neighbouring feature functions for composition.",
)
OLDER_EXAMPLES = (
    "Accepted utility: def rounded_up(value, step): return (max(0, value) + step - 1) // step",
    "Accepted utility: def positive_entries(values): return [item for item in values if item > 0]",
    "Accepted utility: def fee_after_credit(fee, credit): return max(fee - credit, 0)",
    "Accepted utility: def ordered_ids(rows): return [row[0] for row in sorted(rows, key=lambda row: (row[1], row[0]))]",
    "Accepted utility: def first_ids(rows): return list(dict.fromkeys(row[0] for row in rows))",
)


def transcript():
    """Deterministic operational context; it contains no held-out solutions."""
    regions = ("quay", "north", "inland", "canal", "airport", "market")
    hazards = ("pallet-count mismatch", "handoff pending", "billing review", "carrier reschedule", "closure notice")
    for index in count():
        region = regions[(index * 7) % len(regions)]
        hazard = hazards[(index * 11) % len(hazards)]
        reference = 3400 + index
        minute = (index * 37) % 1440
        size = 1 + index % 19
        note = RULES[(index + index // 17) % len(RULES)]
        example = OLDER_EXAMPLES[(index // 9) % len(OLDER_EXAMPLES)] if index % 9 == 0 else ""
        yield (
            f"\nHarborOps dispatch revision {reference}. Region {region}, minute {minute}, units {size}. "
            f"Event {hazard}; the dispatcher verified the order and logged the result for the shift lead. "
            f"Maintainer decision: {note} {example}\n"
        )


def feature_prompt(feature: Feature, phase: int) -> str:
    scaffold = Path(__file__).with_name("harbor_engine.py").read_text(encoding="utf-8")
    interface = "\n".join(f"{item.module}.{item.name}({item.parameters})" for item in FEATURES)
    return (
        f"HarborOps release milestone {phase}. Implement this single missing feature in the shared application.\n"
        f"Target module: {feature.module}\nRequired signature: def {feature.name}({feature.parameters}):\n"
        f"Requirements: {feature.contract}\n"
        "Return only one Python function, without annotations, decorators, imports, exception handlers, or nested functions. "
        "Do not write explanatory prose. Standard Python collection methods and builtins such as sorted, sum, min, max, "
        "range, enumerate, set, dict and zip are provided. Neighbouring exported feature functions are in scope.\n\n"
        "Common evidence from the maintainers:\n" + "\n".join(RULES)
        + "\n\nPublic feature interface:\n" + interface
        + "\n\nIdentical starter application source:\n" + scaffold
    )
