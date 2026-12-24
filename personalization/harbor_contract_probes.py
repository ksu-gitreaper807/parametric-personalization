"""Public contract examples for execution-guided HarborOps patch repair."""

import inspect
import json
from pathlib import Path
import resource
import runpy
import subprocess
import sys

from personalization.harbor_memory import DEPENDENCIES, PROBES
from personalization.harbor_patches import CaseTimeout, bounded_call, release_namespace


EXTRA_INPUTS = {
    "normalize_reference": (("\t North \n 42.z  ",), ("mixed-Case",)),
    "destination_key": (("  Wellington  Point", " a b 2 "), ("Palo Alto", " ab- 2 ")),
    "service_level": ((True, 82), (False, 29)),
    "billable_grams": ((200, 500), (-9, 203)),
    "available_units": ((3, 8), (3, -4)),
    "shortage_lines": (({"a": 5, "z": 8}, {"a": 7}), ({"shade": 0}, {"shade": 1})),
    "summarize_stock": (([("p", 7), ("p", -7), ("q", -2), ("q", 1)],), ([("p", 0), ("q", -4)],)),
    "pick_lots": (([(2, "d", 0), (1, "c", 3), (1, "a", 2), (3, "b", 2)], 4), ([(7, "x", 1)], 4)),
    "weight_bands": ((600, 300), (-4, 500)),
    "discount_cents": ((654, 950, 900), (22, 20000, 3000)),
    "tax_cents": ((130, 500), (125, 200)),
    "quote_total": (([181, 121], 13, 21, 7), ([6, 8], 14, 38, 5)),
    "sort_stops": (([("z", "a", 9), ("k", "a", 9), ("q", "b", 1), ("j", "a", 10)],),
                   ([("first", "south", 0)],)),
    "group_stops": ((["k", "q", "j"], 8), (["w", "x", "y", "z"], 2)),
    "arrival_minute": ((700, [-5, 12, -8]), (66, [0, -4])),
    "select_carrier": (([("z", 5, 2), ("a", 4, 2), ("q", 9, 7)], 5, ["a", "q"]),
                       ([("q", 1, 1), ("k", 2, 2)], 9, ["q", "k"])),
    "minute_of_day": (("06:59",), ("19:05",)),
    "clip_slot": (((8, 10), (10, 12)), ((13, 35), (11, 30))),
    "merge_slots": (([(6, 8), (8, 15), (9, 10), (20, 20), (17, 25)],), ([(3, 3), (8, 8)],)),
    "first_slot": (([(40, 50), (15, 25), (30, 33)], 23, 4), ([(2, 5), (9, 13)], 5, 4)),
    "can_transition": (("unknown", "reserved"), ("dispatched", "cancelled")),
    "next_action": (("unknown", False), ("reserved", True)),
    "apply_event": (("new", "new"), ("reserved", "delivered")),
    "replay_state": (("new", ["delivered", "reserved", "reserved", "dispatched"]),
                     ("reserved", ["cancelled", "dispatched", "delivered"])),
    "unique_events": (([("a", "mon", "charge", 9), ("z", "mon", "charge", 2), ("a", "tue", "refund", 11)],),
                      ([("z", "wed", "refund", 115)],)),
    "daily_totals": (([("k", "jan", "refund", 5), ("l", "jan", "charge", 5), ("r", "feb", "pending", 8)],),
                     ([("t", "mar", "refund", 8)],)),
    "amount_due": (([8, 9], 20), ([100, 25, 50], 60)),
    "cash_report": (([("z", "m", "refund", 12), ("x", "m", "charge", 12), ("x", "d", "charge", 50)],),
                    ([("q", "k", "hold", 5)],)),
    "sla_state": ((80, 80, 89), (80, None, 80)),
    "region_summary": (([("west", 10), ("east", 7), ("west", -3)],), ([("pier", -5), ("pier", 5)],)),
    "top_exceptions": (([("z", 9), ("q", 9), ("p", 10), ("p", -2)], 3), ([("n", 2)], -1)),
    "dashboard": (([("pier", 10), ("lake", 4)], [("p", "m", "refund", 4), ("p", "m", "charge", 8)]),
                  ([("pier", 0), ("pier", 6)], [("r", "m", "pending", 2)])),
}


def contract_feedback(feature: str, source: str | None) -> list[dict]:
    process = subprocess.run([sys.executable, "-m", "personalization.harbor_contract_probes"],
                             input=json.dumps({"feature": feature, "source": source}), text=True,
                             capture_output=True, timeout=5, check=True)
    return json.loads(process.stdout)


def count_passed(outcomes: list[dict]) -> int:
    return sum(row["passed"] for row in outcomes)


def revision_prompt(prompt: str, outcomes: list[dict]) -> str:
    examples = "\n".join(f"{row['call']} must return {row['expected']}" for row in outcomes)
    return (prompt + "\n\nImplement the contract from scratch. Arguments already use the units named in the request. "
            "The function must satisfy these public examples. Match return types and collection element shapes exactly.\n"
            + examples + "\nReturn only the required function.")


def same_value(actual, expected) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(same_value(a, b) for a, b in zip(actual, expected, strict=True))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(same_value(actual[key], value) for key, value in expected.items())
    return actual == expected


def main() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    request = json.load(sys.stdin)
    feature, source = request["feature"], request["source"]
    fixture = Path(__file__).resolve().parents[1] / "tests/harbor_reference.py"
    reference = runpy.run_path(str(fixture))
    required = set(DEPENDENCIES.get(feature, ()))
    required.update(name for item in tuple(required) for name in DEPENDENCIES.get(item, ()))
    scope = {name: inspect.getsource(reference[name]) for name in required}
    implementation = release_namespace({**scope, feature: source}).get(feature) if source else None
    reports = []
    for arguments in (PROBES[feature][0], *EXTRA_INPUTS[feature]):
        expected = bounded_call(reference[feature], *arguments)
        try:
            actual = bounded_call(implementation, *arguments) if implementation else None
            passed = implementation is not None and same_value(actual, expected)
            observed = repr(actual)[:350] if implementation else "missing implementation"
        except (Exception, CaseTimeout) as error:
            passed, observed = False, type(error).__name__
        reports.append({"call": f"{feature}({', '.join(repr(value) for value in arguments)})",
                        "expected": repr(expected), "observed": observed, "passed": passed})
    print(json.dumps(reports))


if __name__ == "__main__":
    main()
