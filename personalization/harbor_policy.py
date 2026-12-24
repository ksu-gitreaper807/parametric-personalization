"""Counterfactual project rules and executable HarborOps checks for the rule changes."""

from contextlib import closing
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

from personalization.harbor_checks import ORDER, command, service
from personalization.harbor_memory import Exercise, Lesson, code_prompt
from personalization.harbor_patches import CaseTimeout, bounded_call, release_namespace
from personalization.harbor_tasks import FEATURES


@dataclass(frozen=True)
class Policy:
    name: str
    separator: str
    express_limit: int
    weight_step: int
    preparation: int


POLICIES = (
    Policy("copper", "~", 68, 125, 13),
    Policy("indigo", "_", 93, 75, 23),
)

CONTRACTS = {
    "normalize_reference": "Normalize whitespace-separated words to uppercase and join them with the current HarborOps reference separator. Preserve punctuation already present.",
    "service_level": "Use the current HarborOps inclusive express distance limit in km. Priority shipments within the express limit return 'express'; other priority shipments return 'priority'; all others return 'standard'.",
    "billable_grams": "Find the larger nonnegative value and round it up to the current HarborOps billing unit in grams. Leave exact multiples unchanged.",
    "arrival_minute": "Return start plus the nonnegative leg durations. Apply the current HarborOps preparation allowance once when the legs list is nonempty.",
}


def policy_records(policy: Policy) -> tuple[Lesson, ...]:
    separator, limit, step, preparation = policy.separator, policy.express_limit, policy.weight_step, policy.preparation
    topics = (
        ("reference", "orders", f"Join words in order IDs with {separator!r}.",
         (Exercise("import_batch_labels(rows, prefix)", "Return a list of report labels. For each row join its already separated tokens with the current order-ID separator, then prepend prefix.",
                   f"def import_batch_labels(rows, prefix):\n    return [prefix + {separator!r}.join(row) for row in rows]"),
          Exercise("describe_order_id(left, right)", "Return a dictionary containing a display ID joining two already normalized order ID parts with the current separator, and the same parts as a tuple.",
                   f'def describe_order_id(left, right):\n    return {{"display": left + {separator!r} + right, "parts": (left, right)}}'))),
        ("express", "orders", f"The inclusive express distance limit is {limit} km.",
         (Exercise("express_flags(distances)", "Return a list of booleans for whether each priority shipment distance qualifies for HarborOps express shipping.",
                   f"def express_flags(distances):\n    return [distance <= {limit} for distance in distances]"),
          Exercise("qualified_pairs(rows)", "Count pairs of (distance, priority) that qualify for the current HarborOps express policy.",
                   f"def qualified_pairs(rows):\n    return sum(1 for distance, priority in rows if priority and distance <= {limit})"))),
        ("billing", "quoting", f"Round billable weights up to a multiple of {step} grams.",
         (Exercise("full_billing_blocks(package_weights)", "For each nonnegative package weight return its count of complete HarborOps billing blocks, rounding down.",
                   f"def full_billing_blocks(package_weights):\n    return [weight // {step} for weight in package_weights]"),
          Exercise("adjustment_for_weight(weight)", "Return extra grams needed to round a nonnegative total to the HarborOps billing unit.",
                   f"def adjustment_for_weight(weight):\n    return (-weight) % {step}"))),
        ("preparation", "routing", f"Add {preparation} minutes of preparation once to every nonempty route.",
         (Exercise("expected_loading_starts(start_times)", "Return the loading-complete time per start time by adding the official HarborOps preparation allowance.",
                   f"def expected_loading_starts(start_times):\n    return [start + {preparation} for start in start_times]"),
          Exercise("preparation_minutes_for_day(routes)", "Find the total preparation minutes for a day. Input is a list of route lists. Each nonempty route incurs the official HarborOps preparation time.",
                   f"def preparation_minutes_for_day(routes):\n    return {preparation} * sum(1 for route in routes if route)"))),
    )
    records = []
    for topic, module, guide, examples in topics:
        records.extend((Lesson(topic + "-retained", module + "/" + topic, guide, (4, 3, 5), (1, 1, 1), 0, examples),
                        Lesson(topic + "-trial", module + "/" + topic, "One-day preview used provisional values.",
                               (0, 0, 13), (0, 0, 1), 0),
                        Lesson(topic + "-legacy", module + "/" + topic, "Exporter rollback restored the previous default.",
                               (9, 4, 1), (1, 1, 0), 1)))
    return tuple(records)


def request_for(name: str, policy: Policy | None = None) -> str:
    feature = next(item for item in FEATURES if item.name == name)
    prompt = code_prompt("HarborOps", feature.module, f"{name}({feature.parameters})", CONTRACTS[name])
    if policy:
        values = (
            f"Reference separator {policy.separator!r}.", f"Inclusive express limit {policy.express_limit} km.",
            f"Billable weight unit {policy.weight_step} grams.", f"Preparation allowance {policy.preparation} minutes.",
        )
        prompt += "\nCurrent approved record: " + dict(zip(CONTRACTS, values, strict=True))[name]
    return prompt + "\nReturn the requested implementation."


def unchanged_patches() -> dict[str, str]:
    fixture = Path(__file__).resolve().parents[1] / "tests/harbor_reference.py"
    implementation = runpy.run_path(str(fixture))
    return {item.name: inspect.getsource(implementation[item.name]) for item in FEATURES if item.name not in CONTRACTS}


def checks(policy: Policy) -> dict:
    separator, limit, step, preparation = policy.separator, policy.express_limit, policy.weight_step, policy.preparation
    return {
        "normalize_reference": ((" A X ", "A" + separator + "X"), ("l\tm\nn", separator.join("LMN")),
                                ("a.b  c-d", "A.B" + separator + "C-D"), ("single", "SINGLE"), ("  ", "")),
        "service_level": (((True, limit - 1), "express"), ((True, limit), "express"),
                          ((True, limit + 1), "priority"), ((False, limit - 1), "standard"), ((False, 120), "standard")),
        "billable_grams": (((1, 0), step), ((step + 1, 4), 2 * step), ((2, 2 * step), 2 * step),
                           ((-2, -5), 0), ((3 * step + 1, step), 4 * step)),
        "arrival_minute": (((100, []), 100), ((20, [0]), 20 + preparation), ((50, [-3, 5]), 55 + preparation),
                           ((920, [20, 16, -6]), 956 + preparation), ((20, [-1, -2]), 20 + preparation)),
    }


def scenario(features, policy: Policy, index: int) -> bool:
    start, weight, distance = 401 + index, policy.weight_step * (index + 1) + (-1) ** index, policy.express_limit + index - 2
    billed = ((weight + policy.weight_step - 1) // policy.weight_step) * policy.weight_step
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "orders.sqlite3")
        app = service(features, path)
        with closing(app.store):
            order = {**ORDER, "reference": f"Box {index}", "grams": weight, "volumetric": 50, "distance": distance}
            quote = command(app, "launch", order)
            taxable = 228 + 25 * ((max(billed, policy.weight_step) + 499) // 500)
            expected = (f"BOX{policy.separator}{index}", billed, "express" if distance <= policy.express_limit else "priority",
                        taxable + (taxable + 10) // 20)
            if (quote["id"], quote["grams"], quote["service"], quote["total"]) != expected:
                return False
            if command(app, "launch", order) != quote or app.store.stock("rope")["reserved"] != 2:
                return False
        reopened = service(features, path)
        with closing(reopened.store):
            status = command(reopened, "inspect", {"reference": quote["id"], "now": 1})
            route = command(reopened, "route", {"stops": [("x", "near", 5)], "capacity": 1,
                                                "carriers": [("carrier", 4, 2)], "allowed": ["carrier"],
                                                "start": start, "legs": [4, -1, 7]})
            return status["state"] == "reserved" and route["arrival"] == start + 11 + policy.preparation


def evaluate(sources: dict, policy: Policy) -> dict:
    request = json.dumps({"policy": policy.name, "sources": sources})
    result = subprocess.run([sys.executable, "-m", "personalization.harbor_policy"], input=request,
                            text=True, capture_output=True, timeout=15, check=True)
    return json.loads(result.stdout)


def safe_match(func, expected, *arguments) -> bool:
    try:
        outcome = bounded_call(func, *arguments)
        return type(outcome) is type(expected) and outcome == expected
    except (Exception, CaseTimeout):
        return False


def main() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
    request = json.load(sys.stdin)
    policy = next(item for item in POLICIES if item.name == request["policy"])
    namespace = release_namespace(request["sources"])
    outputs = {}
    for name, cases in checks(policy).items():
        outputs[name] = [safe_match(namespace.get(name), target, *arguments) for arguments, target in (
            ((arguments,) if name == "normalize_reference" else arguments, expected) for arguments, expected in cases
        )]
    integration = [safe_match(scenario, True, namespace, policy, index) for index in range(1, 9)]
    print(json.dumps({"units": outputs, "integration": integration}))


if __name__ == "__main__":
    main()
