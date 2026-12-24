"""HarborOps: persistent orders, stock, dispatch, and accounts."""

from contextlib import contextmanager
import json
import sqlite3
from typing import Callable


SCHEMA = """
CREATE TABLE IF NOT EXISTS stock (
    sku TEXT PRIMARY KEY,
    on_hand INTEGER NOT NULL CHECK(on_hand >= 0),
    reserved INTEGER NOT NULL DEFAULT 0 CHECK(reserved >= 0 AND reserved <= on_hand)
);
CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    sku TEXT NOT NULL REFERENCES stock(sku),
    units INTEGER NOT NULL CHECK(units > 0),
    region TEXT NOT NULL,
    destination TEXT NOT NULL,
    service TEXT NOT NULL,
    grams INTEGER NOT NULL CHECK(grams >= 0),
    total INTEGER NOT NULL CHECK(total >= 0),
    due INTEGER NOT NULL,
    state TEXT NOT NULL,
    delivered INTEGER
);
CREATE TABLE IF NOT EXISTS transitions (
    seq INTEGER PRIMARY KEY, order_id TEXT NOT NULL REFERENCES orders(id),
    state TEXT NOT NULL, minute INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS payments (
    seq INTEGER PRIMARY KEY, event_id TEXT NOT NULL, day TEXT NOT NULL,
    kind TEXT NOT NULL, cents INTEGER NOT NULL CHECK(cents >= 0)
);
"""


class DispatchError(ValueError):
    """The requested operation violates a dispatch precondition."""


class DispatchStore:
    def __init__(self, path: str = ":memory:") -> None:
        self.connection = sqlite3.connect(path, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(SCHEMA)

    def close(self) -> None:
        self.connection.close()

    @contextmanager
    def transaction(self):
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.connection.rollback()
            raise
        else:
            self.connection.commit()

    def stock(self, sku: str) -> dict:
        row = self.connection.execute("SELECT * FROM stock WHERE sku = ?", (sku,)).fetchone()
        if row is None:
            raise DispatchError(f"Unknown stock: {sku}")
        return dict(row)

    def set_stock(self, sku: str, quantity: int) -> None:
        self.connection.execute(
            "INSERT INTO stock(sku,on_hand) VALUES(?,?) ON CONFLICT(sku) DO UPDATE SET on_hand=excluded.on_hand",
            (sku, quantity),
        )

    def reserve(self, sku: str, units: int) -> None:
        self.connection.execute("UPDATE stock SET reserved=reserved+? WHERE sku=?", (units, sku))

    def order(self, reference: str) -> dict | None:
        row = self.connection.execute("SELECT * FROM orders WHERE id=?", (reference,)).fetchone()
        return dict(row) if row is not None else None

    def add_order(self, order: dict) -> None:
        self.connection.execute(
            """INSERT INTO orders(id,sku,units,region,destination,service,grams,total,due,state)
               VALUES(:id,:sku,:units,:region,:destination,:service,:grams,:total,:due,:state)""",
            order,
        )

    def move(self, reference: str, target: str, minute: int) -> None:
        self.connection.execute(
            "UPDATE orders SET state=?,delivered=CASE WHEN ?='delivered' THEN ? ELSE delivered END WHERE id=?",
            (target, target, minute, reference),
        )
        self.connection.execute("INSERT INTO transitions(order_id,state,minute) VALUES(?,?,?)", (reference, target, minute))

    def transitions(self, reference: str) -> list[str]:
        return [row["state"] for row in self.connection.execute(
            "SELECT state FROM transitions WHERE order_id=? ORDER BY seq", (reference,),
        )]

    def payment(self, event_id: str, day: str, kind: str, cents: int) -> None:
        self.connection.execute("INSERT INTO payments(event_id,day,kind,cents) VALUES(?,?,?,?)", (event_id, day, kind, cents))

    def entries(self) -> list[tuple]:
        return [tuple(row) for row in self.connection.execute("SELECT event_id,day,kind,cents FROM payments ORDER BY seq")]

    def order_values(self) -> list[tuple]:
        return [tuple(row) for row in self.connection.execute("SELECT region,total FROM orders ORDER BY id")]


class HarborOps:
    """Wire independently developed features into a single transactional release."""

    def __init__(self, store: DispatchStore, features: dict[str, Callable]) -> None:
        self.store = store
        self.features = features

    def launch(self, specification: dict) -> dict:
        use = self.features
        reference = use["normalize_reference"](specification["reference"])
        units = int(specification["units"])
        sku = specification["sku"]
        if not reference or units < 1:
            raise DispatchError("A nonempty reference and positive quantity are required.")
        with self.store.transaction():
            existing = self.store.order(reference)
            if existing is not None:
                if (existing["sku"], existing["units"]) != (sku, units):
                    raise DispatchError("The reference already names a different order.")
                return existing
            stock = self.store.stock(sku)
            available = use["available_units"](stock["on_hand"], stock["reserved"])
            if use["shortage_lines"]({sku: units}, {sku: available}):
                raise DispatchError("Insufficient unreserved stock.")
            grams = use["billable_grams"](specification["grams"], specification["volumetric"])
            shipping = use["weight_bands"](grams, 500) * 25
            items = [int(specification["unit_cents"]) * units]
            discount = use["discount_cents"](sum(items), 500, 100)
            taxable = max(sum(items) - discount, 0) + shipping
            tax = use["tax_cents"](taxable, 500)
            total = use["quote_total"](items, shipping, discount, tax)
            order = {
                "id": reference, "sku": sku, "units": units, "region": specification["region"],
                "destination": use["destination_key"](specification["city"], specification["postal"]),
                "service": use["service_level"](specification["priority"], specification["distance"]),
                "grams": grams, "total": total, "due": use["minute_of_day"](specification["due"]),
                "state": "reserved",
            }
            self.store.reserve(sku, units)
            self.store.add_order(order)
            result = self.store.order(reference)
            if result is None:
                raise RuntimeError("The inserted order row is missing.")
            return result

    def change(self, reference: str, target: str, minute: int) -> str:
        with self.store.transaction():
            row = self.store.order(reference)
            if row is None:
                raise DispatchError("Unknown dispatch order.")
            state = self.features["apply_event"](row["state"], target)
            if state != row["state"]:
                self.store.move(reference, state, minute)
                if state == "cancelled":
                    self.store.reserve(row["sku"], -row["units"])
            return state

    def route(self, request: dict) -> dict:
        use = self.features
        ids = use["sort_stops"](request["stops"])
        return {
            "batches": use["group_stops"](ids, request["capacity"]),
            "carrier": use["select_carrier"](request["carriers"], len(ids), request["allowed"]),
            "arrival": use["arrival_minute"](request["start"], request["legs"]),
        }

    def schedule(self, slots: list, window: tuple, ready: int, duration: int) -> int | None:
        use = self.features
        clipped = [use["clip_slot"](slot, window) for slot in slots]
        merged = use["merge_slots"]([item for item in clipped if item is not None])
        return use["first_slot"](merged, ready, duration)

    def collect(self, rows: list[tuple]) -> dict:
        with self.store.transaction():
            for event_id, day, kind, cents in rows:
                self.store.payment(event_id, day, kind, cents)
        return self.features["dashboard"](self.store.order_values(), self.store.entries())

    def inspect(self, reference: str, now: int) -> dict:
        row = self.store.order(reference)
        if row is None:
            raise DispatchError("Unknown dispatch order.")
        result = dict(row)
        result["sla"] = self.features["sla_state"](row["due"], row["delivered"], now)
        result["next"] = self.features["next_action"](row["state"], False)
        result["transitions"] = self.store.transitions(reference)
        return result


def execute_json(app: HarborOps, message: str) -> str:
    """Public local command boundary, shared by all assembled releases."""
    request = json.loads(message)
    operation = request.get("operation")
    payload = request.get("payload", {})
    routes = {
        "launch": lambda: app.launch(payload),
        "inspect": lambda: app.inspect(payload["reference"], payload["now"]),
        "change": lambda: app.change(payload["reference"], payload["state"], payload["minute"]),
        "schedule": lambda: app.schedule(payload["slots"], payload["window"], payload["ready"], payload["duration"]),
        "route": lambda: app.route(payload),
        "collect": lambda: app.collect(payload["entries"]),
    }
    if operation not in routes:
        raise DispatchError("Unknown operation.")
    return json.dumps({"result": routes[operation]()}, sort_keys=True)
