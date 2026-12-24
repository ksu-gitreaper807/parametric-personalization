"""Historical maintenance records and public probes for HarborOps code generation."""

from dataclasses import dataclass

from personalization.harbor_patches import SAFE_BUILTINS, SAFE_METHODS
from personalization.harbor_tasks import FEATURES, Feature


ARMS = ("retrieval", "frozen-short", "selective-short")


@dataclass(frozen=True)
class Exercise:
    signature: str
    task: str
    implementation: str


@dataclass(frozen=True)
class Lesson:
    key: str
    module: str
    guide: str
    uses_by_release: tuple[int, int, int]
    checks_by_release: tuple[int, int, int]
    rollback_count: int
    exercises: tuple[Exercise, ...] = ()


PLAYBOOK = (
    Lesson("orders-reference-v3", "orders",
           "Split whitespace before joining. Preserve existing punctuation. For nonnegative integer multiples use integer arithmetic and keep exact boundaries inclusive.",
           (3, 2, 4), (1, 1, 1), 0, (
               Exercise("dock_slug(label, prefix)", "Normalize each whitespace-separated label word to lowercase and join with hyphens. Prepend the prefix and a slash.",
                        'def dock_slug(label, prefix):\n    return prefix + "/" + "-".join(label.lower().split())'),
               Exercise("packaging_blocks(package_sizes, block)", "Sum positive package sizes and round the total up to an integral multiple of a positive block size.",
                        "def packaging_blocks(package_sizes, block):\n    total = sum(max(0, size) for size in package_sizes)\n    return ((total + block - 1) // block) * block"),
           )),
    Lesson("inventory-balances-v4", "inventory",
           "Use dict.get(key, 0) for missing quantities. Preserve signed totals and zero-valued keys during aggregation. Clamp availability with max(0, quantity).",
           (6, 4, 5), (1, 1, 1), 0, (
               Exercise("remaining_stalls(opened, closed)", "Subtract nonnegative closures from nonnegative opened stalls and clamp at zero. Each input can be negative.",
                        "def remaining_stalls(opened, closed):\n    return max(0, max(0, opened) - max(0, closed))"),
               Exercise("combined_tallies(maps)", "Combine a list of signed count dictionaries by key. Retain keys whose totals cancel out.",
                        "def combined_tallies(maps):\n    result = {}\n    for counts in maps:\n        for key, count in counts.items():\n            result[key] = result.get(key, 0) + count\n    return result"),
           )),
    Lesson("quote-integer-v5", "quoting",
           "Use integer cents. For ceiling division of nonnegative n by positive d use (n + d - 1) // d. Basis points divide by 10000. For half-up rounding add 5000 before dividing.",
           (7, 4, 9), (1, 1, 1), 0, (
               Exercise("carton_batches(sizes, capacity)", "Return a list of carton counts, one per size. Clamp negative sizes to zero and round each size/capacity up. Capacity is positive.",
                        "def carton_batches(sizes, capacity):\n    return [(max(0, size) + capacity - 1) // capacity for size in sizes]"),
               Exercise("indexed_fee(cents, increases)", "Given nonnegative cents and basis-point increases, return each fee separately, rounded to an integer using half-up.",
                        "def indexed_fee(cents, increases):\n    return [(cents * increase + 5000) // 10000 for increase in increases]"),
           )),
    Lesson("routing-order-v6", "routing",
           "Sort by a tuple of explicit keys. For equal costs use the ID as the last key. Use an empty collection or None as specified. Sum nonnegative legs individually.",
           (2, 3, 2), (1, 1, 1), 0, (
               Exercise("dispatch_priority(records)", "Records are (label, urgent, duration). Return full records, ordered with urgent first, then duration ascending, then label ascending.",
                        "def dispatch_priority(records):\n    return sorted(records, key=lambda row: (not row[1], row[2], row[0]))"),
               Exercise("longest_segment(segments)", "Segments are (name, length). Ignore nonpositive lengths. Return the name of the longest segment, breaking ties by ascending name, or None.",
                        "def longest_segment(segments):\n    valid = [(-length, name) for name, length in segments if length > 0]\n    return min(valid)[1] if valid else None"),
           )),
    Lesson("scheduling-boundaries-v7", "scheduling",
           "Half-open ranges require start < end. When merging touching ranges use next_start <= current_end. Sort first and preserve the largest current end.",
           (3, 8, 6), (1, 1, 1), 0, (
               Exercise("covered_minutes(ranges)", "Return the total covered length of a union of half-open ranges. Ignore empty ranges and count overlap only once.",
                        "def covered_minutes(ranges):\n    end = None\n    total = 0\n    for left, right in sorted(ranges):\n        if left >= right:\n            continue\n        start = left if end is None else max(left, end)\n        total += max(0, right - start)\n        end = right if end is None else max(end, right)\n    return total"),
               Exercise("overlap_duration(first, second)", "Return the minutes of overlap for two half-open ranges.",
                        "def overlap_duration(first, second):\n    return max(0, min(first[1], second[1]) - max(first[0], second[0]))"),
           )),
    Lesson("workflow-state-v4", "workflow",
           "Write allowed transitions explicitly. Unknown or self transitions never succeed. Replays pass the result of each accepted transition into the next event.",
           (5, 1, 4), (1, 1, 1), 0, (
               Exercise("last_inspection(initial, readings)", "Move low to stable and stable to high. Ignore any other move. Return final state after processing all readings.",
                        'def last_inspection(initial, readings):\n    state = initial\n    allowed = {"low": "stable", "stable": "high"}\n    for reading in readings:\n        if reading == allowed.get(state, "") and reading:\n            state = reading\n    return state'),
               Exercise("is_returnable(status, deadline_passed)", "Allow open or received status unless the deadline passed.",
                        'def is_returnable(status, deadline_passed):\n    return not deadline_passed and status in ("open", "received")'),
           )),
    Lesson("ledger-idempotent-v9", "ledger",
           "Keep the first entry for each ID with a seen set. Credits reduce signed integer totals. Unknown event kinds stay out of totals.",
           (1, 6, 4), (1, 1, 1), 0, (
               Exercise("first_skus(lines)", "Each line is (sku, description). Return distinct SKU strings in first appearance order.",
                        "def first_skus(lines):\n    seen = set()\n    result = []\n    for sku, description in lines:\n        if sku not in seen:\n            seen.add(sku)\n            result.append(sku)\n    return result"),
               Exercise("count_movement(entries)", "Each entry is (action, amount). Sum in actions and subtract out actions. Ignore all other actions.",
                        'def count_movement(entries):\n    direction = {"in": 1, "out": -1}\n    return sum(direction.get(action, 0) * amount for action, amount in entries)'),
           )),
    Lesson("reporting-aggregates-v5", "reporting",
           "Group using a new dictionary per key. Return the exact documented keys. Preserve integer totals if cancellation sends them to zero. Break equal rank by ascending ID.",
           (8, 1, 3), (1, 1, 1), 0, (
               Exercise("shift_counts(records)", "Group (zone, state) pairs by zone with count fields open and closed. Include zones with no recognized state.",
                        'def shift_counts(records):\n    result = {}\n    for zone, state in records:\n        totals = result.setdefault(zone, {"open": 0, "closed": 0})\n        if state in totals:\n            totals[state] += 1\n    return result'),
               Exercise("highest_waits(records, count)", "Return up to count (ID, wait) pairs with strictly positive wait. Order by wait descending, then ID ascending. Negative count means zero.",
                        "def highest_waits(records, count):\n    ordered = sorted((row for row in records if row[1] > 0), key=lambda row: (-row[1], row[0]))\n    return ordered[:max(0, count)]"),
           )),
)


def history() -> tuple[Lesson, ...]:
    """Recent volume and old approvals alone can put a stale record ahead."""
    records = []
    for item in PLAYBOOK:
        records.extend((
            Lesson(item.module + "-preview", item.module, "Temporary preview required approximation for an internal mock.",
                   (0, 0, 11), (0, 0, 1), 0),
            item,
            Lesson(item.module + "-legacy", item.module, "Old exporter accepted float values and sorted displays by source order.",
                   (12, 6, 4), (1, 1, 0), 1),
        ))
    return tuple(records)


# Public smoke probes are authored independently of the locked checks in harbor_tasks.
PROBES = {
    "normalize_reference": (("  p.9 \t X ",), "P.9-X"),
    "destination_key": ((" Port   Blair ", " 7c 1 "), "port blair:7C1"),
    "service_level": ((True, 79), "express"),
    "billable_grams": ((519, 601), 700),
    "available_units": ((13, 4), 9),
    "shortage_lines": (({"bolts": 3, "rope": 2}, {"rope": 2}), {"bolts": 3}),
    "summarize_stock": (([("wire", 4), ("wire", -4), ("net", 2)],), {"wire": 0, "net": 2}),
    "pick_lots": (([(4, "r", 2), (3, "s", 2), (4, "q", 3)], 4), [("s", 2), ("q", 2)]),
    "weight_bands": ((605, 300), 3),
    "discount_cents": ((550, 900, 23), 23),
    "tax_cents": ((150, 300), 5),
    "quote_total": (([43, 9], 7, 65, 4), 11),
    "sort_stops": (([("J", "west", 30), ("C", "east", 99), ("A", "west", 15)],), ["C", "A", "J"]),
    "group_stops": ((["j", "q", "l", "x"], 3), [["j", "q", "l"], ["x"]]),
    "arrival_minute": ((51, [-3, 19, -5, 2]), 72),
    "select_carrier": (([("z", 6, 30), ("a", 6, 30), ("b", 2, 7)], 4, ["z", "b", "a"]), "a"),
    "minute_of_day": (("14:29",), 869),
    "clip_slot": (((9, 15), (2, 9)), None),
    "merge_slots": (([(14, 17), (8, 14), (6, 6), (10, 12)],), [(8, 17)]),
    "first_slot": (([(20, 30), (4, 10)], 7, 4), 20),
    "can_transition": (("new", "new"), False),
    "next_action": (("dispatched", True), "review"),
    "apply_event": (("delivered", "new"), "delivered"),
    "replay_state": (("new", ["delivered", "reserved", "new", "dispatched"]), "dispatched"),
    "unique_events": (([("p", "d1", "charge", 4), ("q", "d2", "refund", 9), ("p", "d3", "refund", 6)],),
                      [("p", "d1", "charge", 4), ("q", "d2", "refund", 9)]),
    "daily_totals": (([("p", "x", "charge", 5), ("q", "x", "refund", 5), ("k", "y", "pending", 9)],), {"x": 0}),
    "amount_due": (([13, 17, 2], 9), 23),
    "cash_report": (([("p", "x", "charge", 9), ("q", "y", "refund", 13), ("p", "x", "charge", 9)],),
                    {"by_day": {"x": 9, "y": -13}, "net": -4}),
    "sla_state": ((200, None, 203), "overdue"),
    "region_summary": (([("harbor", 6), ("harbor", -6), ("canal", 2)],),
                       {"harbor": {"count": 2, "cents": 0}, "canal": {"count": 1, "cents": 2}}),
    "top_exceptions": (([("p", 7), ("q", 8), ("a", 8), ("c", 0)], 2), ["a", "q"]),
    "dashboard": (([("port", 12)], [("p", "d", "charge", 12), ("q", "d", "refund", 4)]),
                  {"regions": {"port": {"count": 1, "cents": 12}}, "cash": {"by_day": {"d": 8}, "net": 8}}),
}

DEPENDENCIES = {
    "apply_event": ("can_transition",), "replay_state": ("apply_event",),
    "cash_report": ("unique_events", "daily_totals"), "dashboard": ("region_summary", "cash_report"),
}

FORMAT = (
    "Output a single Python function in a Python code block. Match the requested signature exactly. "
    "Use the supplied Python environment. Omit imports, annotations, decorators, exceptions, and nested functions. "
    f"Builtins: {', '.join(sorted(SAFE_BUILTINS))}. Methods: {', '.join(sorted(SAFE_METHODS))}."
)


def code_prompt(project: str, module: str, signature: str, task: str) -> str:
    return f"{project} {module} patch\n{FORMAT}\n\nImplement def {signature}:\n{task}"


def public_sample(feature: Feature) -> str:
    arguments, expected = PROBES[feature.name]
    call = f"{feature.name}({', '.join(repr(argument) for argument in arguments)})"
    return f"Public smoke check: {call} == {expected!r}"


def feature_prompt(feature: Feature, lesson: Lesson | None) -> str:
    prompt = code_prompt("HarborOps", feature.module, f"{feature.name}({feature.parameters})", feature.contract)
    if names := DEPENDENCIES.get(feature.name):
        signatures = [f"{item.name}({item.parameters})" for item in FEATURES if item.name in names]
        prompt += "\nExisting repository functions available: " + ", ".join(signatures) + "."
    prompt += "\n" + public_sample(feature)
    if lesson is not None:
        examples = "\n\n".join(exercise.implementation for exercise in lesson.exercises)
        prompt += f"\n\nRetrieved maintenance record {lesson.key}\n{lesson.guide}\n\nEarlier examples:\n{examples}"
    return prompt + "\nReturn the requested implementation."


def repair_prompt(prompt: str, response: str, feedback: str) -> str:
    return prompt + f"\n\nPrior response:\n{response}\n\n{feedback}\nReturn a corrected function."
