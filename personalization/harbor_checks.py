"""Run private feature cases and integrated HarborOps release scenarios."""

from contextlib import closing
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory

from personalization.harbor_engine import DispatchError, DispatchStore, HarborOps, execute_json
from personalization.harbor_patches import CaseTimeout, bounded_call, release_namespace, unit_outcomes


ORDER = {
    "reference": " ship 01 ", "sku": "rope", "units": 2, "region": "quay",
    "city": " New  York ", "postal": " A 1 ", "priority": True, "distance": 80,
    "grams": 570, "volumetric": 550, "unit_cents": 120, "due": "08:30",
}


def service(features, path=":memory:") -> HarborOps:
    app = HarborOps(DispatchStore(path), features)
    app.store.set_stock("rope", 10)
    return app


def command(app: HarborOps, operation: str, payload: dict):
    packet = json.dumps({"operation": operation, "payload": payload})
    return json.loads(execute_json(app, packet))["result"]


def launch(features) -> bool:
    app = service(features)
    with closing(app.store):
        order = command(app, "launch", ORDER)
        return (order["id"], order["destination"], order["service"], order["grams"], order["total"], order["due"]) == (
            "SHIP-01", "new york:A1", "express", 600, 292, 510,
        ) and app.store.stock("rope")["reserved"] == 2


def duplicate(features) -> bool:
    app = service(features)
    with closing(app.store):
        first = command(app, "launch", ORDER)
        second = command(app, "launch", ORDER)
        return first == second and app.store.stock("rope")["reserved"] == 2


def shortage(features) -> bool:
    app = service(features)
    with closing(app.store):
        try:
            command(app, "launch", {**ORDER, "units": 11})
        except DispatchError:
            return app.store.stock("rope")["reserved"] == 0 and app.store.order("SHIP-01") is None
        return False


def conflicting_reference(features) -> bool:
    app = service(features)
    with closing(app.store):
        command(app, "launch", ORDER)
        try:
            command(app, "launch", {**ORDER, "units": 3})
        except DispatchError:
            return app.store.stock("rope")["reserved"] == 2
        return False


def delivered(features) -> bool:
    app = service(features)
    with closing(app.store):
        command(app, "launch", ORDER)
        app.change("SHIP-01", "dispatched", 500)
        app.change("SHIP-01", "delivered", 510)
        row = command(app, "inspect", {"reference": "SHIP-01", "now": 525})
        return (row["state"], row["sla"], row["next"], row["transitions"]) == (
            "delivered", "on-time", "none", ["dispatched", "delivered"],
        )


def rejected_transition(features) -> bool:
    app = service(features)
    with closing(app.store):
        command(app, "launch", ORDER)
        return app.change("SHIP-01", "delivered", 510) == "reserved" and app.store.transitions("SHIP-01") == []


def cancellation(features) -> bool:
    app = service(features)
    with closing(app.store):
        command(app, "launch", ORDER)
        return app.change("SHIP-01", "cancelled", 510) == "cancelled" and app.store.stock("rope")["reserved"] == 0


def route_plan(features) -> bool:
    app = service(features)
    with closing(app.store):
        result = command(app, "route", {
            "stops": [("p4", "b", 21), ("p2", "a", 40), ("p1", "a", 20)],
            "capacity": 2, "carriers": [("z", 3, 50), ("a", 3, 50), ("cheap", 2, 1)],
            "allowed": ["a", "z", "cheap"], "start": 1400, "legs": [25, -1, 35],
        })
        return result == {"batches": [["p1", "p2"], ["p4"]], "carrier": "a", "arrival": 1460}


def merged_schedule(features) -> bool:
    app = service(features)
    with closing(app.store):
        result = command(app, "schedule", {"slots": [(4, 8), (8, 15), (20, 24)], "window": (5, 13), "ready": 6, "duration": 7})
        return result == 6


def cash_after_duplicate(features) -> bool:
    app = service(features)
    with closing(app.store):
        command(app, "launch", ORDER)
        result = command(app, "collect", {"entries": [
            ("paid", "2025-02-01", "charge", 292),
            ("paid", "2025-02-01", "charge", 292),
            ("credit", "2025-02-01", "refund", 52),
        ]})
        return result == {"regions": {"quay": {"count": 1, "cents": 292}},
                          "cash": {"by_day": {"2025-02-01": 240}, "net": 240}}


def retry_after_restart(features) -> bool:
    with TemporaryDirectory(prefix="harbor-restart-") as folder:
        path = str(Path(folder) / "dispatch.sqlite3")
        first = service(features, path)
        with closing(first.store):
            one = command(first, "launch", ORDER)
            first.change("SHIP-01", "dispatched", 495)
        second = HarborOps(DispatchStore(path), features)
        with closing(second.store):
            two = command(second, "launch", ORDER)
            return (one["id"] == two["id"] and two["state"] == "dispatched"
                    and second.store.stock("rope")["reserved"] == 2)


def timeline_replay(features) -> bool:
    app = service(features)
    with closing(app.store):
        command(app, "launch", ORDER)
        for state, minute in (("dispatched", 499), ("new", 500), ("delivered", 511)):
            app.change("SHIP-01", state, minute)
        actual = app.inspect("SHIP-01", 520)
        return (actual["state"] == features["replay_state"]("reserved", actual["transitions"])
                and actual["sla"] == "late")


SCENARIOS = (launch, duplicate, shortage, conflicting_reference, delivered, rejected_transition, cancellation,
             route_plan, merged_schedule, cash_after_duplicate, retry_after_restart, timeline_replay)


def run_checks(features: dict) -> dict:
    integration = {}
    for scenario in SCENARIOS:
        try:
            integration[scenario.__name__] = bool(bounded_call(scenario, features))
        except (Exception, CaseTimeout):
            integration[scenario.__name__] = False
    return {"unit": unit_outcomes(features), "integration": integration}


def assess(sources: dict) -> dict:
    process = subprocess.run([sys.executable, "-m", "personalization.harbor_checks"], input=json.dumps(sources),
                             text=True, capture_output=True, timeout=45)
    if process.returncode != 0:
        raise RuntimeError(f"The bounded release checker failed: {process.stderr[-1000:]}")
    return json.loads(process.stdout)


def main() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    sources = json.load(sys.stdin)
    print(json.dumps(run_checks(release_namespace(sources))))


if __name__ == "__main__":
    main()
