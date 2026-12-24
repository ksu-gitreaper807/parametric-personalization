"""Additional assembled-release holdouts using fresh operational inputs."""

from contextlib import closing
import json
from pathlib import Path
import random
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory

from personalization.harbor_checks import ORDER, command, service
from personalization.harbor_patches import CaseTimeout, bounded_call, release_namespace


def second_sku_quote(features):
    app = service(features)
    with closing(app.store):
        app.store.set_stock("cable", 5)
        quote = command(app, "launch", {**ORDER, "reference": "  Dock \t 7 ", "sku": "cable", "units": 3,
                                        "unit_cents": 77, "grams": 101, "volumetric": 400, "due": "07:59"})
        return (quote["id"], quote["total"], quote["grams"], quote["due"]) == ("DOCK-7", 257, 400, 479) and (
            app.store.stock("cable")["reserved"], app.store.stock("rope")["reserved"]
        ) == (3, 0)


def stock_reused_after_cancellation(features):
    app = service(features)
    with closing(app.store):
        order = command(app, "launch", {**ORDER, "units": 3})
        payload = {"reference": order["id"], "state": "cancelled", "minute": 440}
        if command(app, "change", payload) != "cancelled" or command(app, "change", payload) != "cancelled":
            return False
        command(app, "launch", {**ORDER, "reference": "replacement", "units": 9})
        return app.store.stock("rope")["reserved"] == 9 and app.store.order(order["id"])["state"] == "cancelled"


def ledger_persists_across_restart(features):
    with TemporaryDirectory() as folder:
        path = str(Path(folder) / "dispatch.db")
        app = service(features, path)
        with closing(app.store):
            command(app, "collect", {"entries": [
                ("adjust-1", "day-a", "charge", 125), ("adjust-1", "day-a", "charge", 125),
                ("credit-1", "day-a", "refund", 25), ("credit-2", "day-b", "refund", 10),
                ("hold-1", "day-c", "pending", 80),
            ]})
        reopened = service(features, path)
        with closing(reopened.store):
            return command(reopened, "collect", {"entries": []}) == {
                "regions": {}, "cash": {"by_day": {"day-a": 100, "day-b": -10}, "net": 90},
            }


def no_carrier_for_larger_route(features):
    app = service(features)
    with closing(app.store):
        output = command(app, "route", {"stops": [("s2", "main", 7), ("s1", "main", 7), ("s3", "main", 11)],
                                        "capacity": 2, "carriers": [("short", 2, 5), ("outside", 6, 1)],
                                        "allowed": ["short"], "start": 63, "legs": [9, -7, 12]})
        return output == {"batches": [["s1", "s2"], ["s3"]], "carrier": None, "arrival": 84}


def schedule_skips_short_gap(features):
    app = service(features)
    with closing(app.store):
        return command(app, "schedule", {"slots": [(32, 37), (5, 12), (19, 28), (28, 30), (48, 58)],
                                          "window": (10, 55), "ready": 27, "duration": 5}) == 32


def delivery_at_deadline(features):
    app = service(features)
    with closing(app.store):
        order = command(app, "launch", {**ORDER, "reference": "early truck", "due": "07:20"})
        reference = order["id"]
        command(app, "change", {"reference": reference, "state": "dispatched", "minute": 420})
        command(app, "change", {"reference": reference, "state": "delivered", "minute": 440})
        status = command(app, "inspect", {"reference": reference, "now": 500})
        return (status["sla"], status["next"], status["transitions"]) == ("on-time", "none", ["dispatched", "delivered"])


SCENARIOS = (second_sku_quote, stock_reused_after_cancellation, ledger_persists_across_restart,
             no_carrier_for_larger_route, schedule_skips_short_gap, delivery_at_deadline)
TRAJECTORY_SEEDS = tuple(range(1100, 1120))
CONFIRMATION_SEEDS = tuple(range(1200, 1230))


def order_lifecycle(features, seed: int) -> bool:
    rng = random.Random(seed)
    sku, reference = f"sku-{seed}", f"QUAY-{seed}"
    units, unit_price = rng.randint(1, 8), rng.randint(50, 800)
    weight_a, weight_b = rng.randint(20, 850), rng.randint(20, 850)
    distance, priority = rng.choice((32, 79, 80, 81, 140)), rng.choice((True, False))
    expected_service = "standard" if not priority else "express" if distance <= 80 else "priority"
    billed_weight = 100 * ((max(weight_a, weight_b) + 99) // 100)
    line_price = units * unit_price
    after_discount = line_price - min(line_price // 20, 100)
    subtotal = after_discount + 25 * ((billed_weight + 499) // 500)
    expected_total = subtotal + (subtotal + 10) // 20
    due = 360 + rng.randint(0, 400)
    order = {**ORDER, "reference": f" Quay \t {seed} ", "sku": sku, "units": units,
             "unit_cents": unit_price, "grams": weight_a, "volumetric": weight_b, "priority": priority,
             "distance": distance, "due": f"{due // 60:02}:{due % 60:02}", "region": "pier"}
    final_state = "cancelled" if seed % 3 == 0 else "delivered"
    delivered = due + (seed % 5) - 2
    transitions = ["cancelled"] if final_state == "cancelled" else ["dispatched", "delivered"]
    refund = rng.randint(0, expected_total)
    with TemporaryDirectory() as folder:
        path = str(Path(folder) / "flow.db")
        app = service(features, path)
        with closing(app.store):
            app.store.set_stock(sku, units + 2)
            first = command(app, "launch", order)
            if (first["id"], first["total"], first["grams"], first["service"], first["due"], first["state"]) != (
                reference, expected_total, billed_weight, expected_service, due, "reserved",
            ) or command(app, "launch", order) != first or app.store.stock(sku)["reserved"] != units:
                return False
            if command(app, "change", {"reference": reference, "state": "delivered", "minute": due - 40}) != "reserved":
                return False
            for state in transitions:
                minute = due - 20 if state == "dispatched" else delivered
                if command(app, "change", {"reference": reference, "state": state, "minute": minute}) != state:
                    return False
            command(app, "collect", {"entries": [("charge", "today", "charge", expected_total),
                                                 ("charge", "other", "charge", expected_total),
                                                 ("credit", "today", "refund", refund)]})
        reopened = service(features, path)
        with closing(reopened.store):
            status = command(reopened, "inspect", {"reference": reference, "now": due + 5})
            expected_sla = "overdue" if final_state == "cancelled" else "on-time" if delivered <= due else "late"
            ledger = command(reopened, "collect", {"entries": []})
            return (status["state"], status["sla"], status["transitions"], reopened.store.stock(sku)["reserved"]) == (
                final_state, expected_sla, transitions, 0 if final_state == "cancelled" else units,
            ) and ledger == {"regions": {"pier": {"count": 1, "cents": expected_total}},
                             "cash": {"by_day": {"today": expected_total - refund}, "net": expected_total - refund}}


def assess_fresh(sources: dict[str, str], *, trajectories: bool = False, confirmation: bool = False) -> dict[str, bool]:
    arguments = ["--confirmation"] if confirmation else ["--trajectories"] if trajectories else []
    process = subprocess.run([sys.executable, "-m", "personalization.harbor_followup_checks", *arguments],
                             input=json.dumps(sources), text=True, capture_output=True, timeout=12, check=True)
    return json.loads(process.stdout)


def main() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
    features = release_namespace(json.load(sys.stdin))
    results = {}
    seeds = CONFIRMATION_SEEDS if "--confirmation" in sys.argv else TRAJECTORY_SEEDS
    cases = [(f"lifecycle_{seed}", order_lifecycle, (seed,)) for seed in seeds] if sys.argv[1:] else [
        (scenario.__name__, scenario, ()) for scenario in SCENARIOS
    ]
    for name, scenario, arguments in cases:
        try:
            results[name] = bool(bounded_call(scenario, features, *arguments))
        except (Exception, CaseTimeout):
            results[name] = False
    print(json.dumps(results))


if __name__ == "__main__":
    main()
