"""Held-out feature work for HarborOps, an offline dispatch application."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Feature:
    module: str
    name: str
    parameters: str
    contract: str
    cases: tuple[tuple[tuple, object], ...]


ORDERS = (
    Feature("orders", "normalize_reference", "text",
            "Normalize a reference by trimming whitespace, uppercasing, and joining whitespace-separated words with one hyphen. Preserve existing punctuation.",
            (((" ab 12 ",), "AB-12"), (("a\tb",), "A-B"), (("",), ""), (("Hi-X",), "HI-X"),
             ((" aa \n bb \t cc ",), "AA-BB-CC"), ((" x.y ",), "X.Y"))),
    Feature("orders", "destination_key", "city, postal",
            "Return lowercased city words joined by single spaces, then a colon, then the uppercased postal string with all whitespace removed.",
            (((" New  York ", " a 1 "), "new york:A1"), (("Oslo", " 0185"), "oslo:0185"),
             (("", "A"), ":A"), (("LA", ""), "la:"), (("A\tB", "a\t1"), "a b:A1"), ((" X ", " y Z "), "x:YZ"))),
    Feature("orders", "service_level", "priority, distance_km",
            "Return 'express' for priority orders up to and including 80 km, 'priority' for the remaining priority orders, and 'standard' otherwise.",
            (((True, 80), "express"), ((True, 81), "priority"), ((False, 40), "standard"),
             ((True, 0), "express"), ((False, 80), "standard"), ((True, 200), "priority"))),
    Feature("orders", "billable_grams", "actual, volumetric",
            "Return the larger nonnegative weight rounded up to a multiple of 100 grams. Negative weights count as zero.",
            (((101, 150), 200), ((200, 100), 200), ((-1, -2), 0), ((0, 1), 100), ((499, 500), 500), ((-3, 705), 800))),
)

INVENTORY = (
    Feature("inventory", "available_units", "on_hand, reserved",
            "Subtract nonnegative reserved units from nonnegative stock, clamping the result at zero.",
            (((8, 2), 6), ((2, 8), 0), ((5, -2), 5), ((-5, 2), 0), ((4, 4), 0), ((10, 0), 10))),
    Feature("inventory", "shortage_lines", "requested, available",
            "Return a dict of strictly positive shortages by SKU. Inputs are nonnegative dict quantities and missing stock means zero.",
            ((({"a": 4}, {"a": 3}), {"a": 1}), (({"a": 2}, {}), {"a": 2}), (({"a": 2}, {"a": 2}), {}),
             (({}, {"a": 2}), {}), (({"b": 1, "a": 5}, {"a": 3}), {"b": 1, "a": 2}),
             (({"a": 0}, {}), {}))),
    Feature("inventory", "summarize_stock", "rows",
            "Rows are (sku, delta) pairs. Return summed signed quantities per SKU, retaining a SKU whose total is zero.",
            ((([("a", 2), ("a", -2)],), {"a": 0}), (([],), {}), (([("b", -3)],), {"b": -3}),
             (([("a", 1), ("b", 2), ("a", 3)],), {"a": 4, "b": 2}),
             (([("x", 0)],), {"x": 0}), (([("x", -1), ("x", -1)],), {"x": -2}))),
    Feature("inventory", "pick_lots", "lots, quantity",
            "Lots are (expiry, id, stock) with nonnegative stock. Sort by earliest expiry then ascending id. Return (id, taken) pairs in that order, skipping zero takes and stopping at the requested quantity.",
            ((([(2, "b", 5), (1, "a", 2)], 4), [("a", 2), ("b", 2)]), (([], 3), []),
             (([(1, "b", 3), (1, "a", 2)], 1), [("a", 1)]), (([(1, "a", 2)], 0), []),
             (([(1, "x", 0), (2, "y", 1)], 5), [("y", 1)]), (([(1, "a", 1), (2, "b", 4)], 1), [("a", 1)]))),
)

QUOTING = (
    Feature("quoting", "weight_bands", "grams, band",
            "For positive band size, return the number of bands needed for nonnegative grams, rounding up. Clamp negative grams to zero.",
            (((0, 500), 0), ((501, 500), 2), ((500, 500), 1), ((-2, 10), 0), ((9, 3), 3), ((10, 3), 4))),
    Feature("quoting", "discount_cents", "subtotal, bps, cap",
            "For nonnegative inputs, calculate integer-basis-point discount rounded down, bounded by cap and subtotal.",
            (((100, 500, 1000), 5), ((199, 500, 50), 9), ((200, 5000, 15), 15),
             ((100, 20000, 1000), 100), ((0, 100, 2), 0), ((1000, 333, 35), 33))),
    Feature("quoting", "tax_cents", "amount, bps",
            "For nonnegative inputs, calculate amount times basis points divided by 10000, rounded half up. Return integer cents.",
            (((100, 500), 5), ((110, 500), 6), ((109, 500), 5), ((0, 3000), 0),
             ((999, 0), 0), ((150, 100), 2))),
    Feature("quoting", "quote_total", "items, shipping, discount, tax",
            "Total integer cents: clamp the sum of item cents minus discount at zero, then add shipping and already-calculated tax.",
            ((([100, 200], 10, 20, 5), 295), (([], 10, 4, 0), 10),
             (([5], 2, 9, 1), 3), (([10], 0, 0, 0), 10), (([99, 1], 5, 100, 5), 10),
             (([250], 25, 90, 12), 197))),
)

ROUTING = (
    Feature("routing", "sort_stops", "stops",
            "Each stop is (id, zone, due_minute). Return stop IDs sorted by zone alphabetically, earliest due minute, then id.",
            ((([("z", "b", 1), ("q", "a", 5)],), ["q", "z"]), (([],), []),
             (([("b", "a", 0), ("a", "a", 0)],), ["a", "b"]),
             (([("x", "a", 2), ("y", "a", 1)],), ["y", "x"]), (([("a", "z", 5)],), ["a"]),
             (([("a", "b", 0), ("b", "a", 9), ("c", "a", 8)],), ["c", "b", "a"]))),
    Feature("routing", "group_stops", "ids, capacity",
            "Partition the ID list in order into lists of at most capacity. Capacity is positive. Empty input yields an empty list.",
            (((["a", "b", "c"], 2), [["a", "b"], ["c"]]), (([], 1), []), ((["a", "b"], 1), [["a"], ["b"]]),
             ((["a"], 9), [["a"]]), ((["a", "b"], 2), [["a", "b"]]), ((["a", "b", "c"], 3), [["a", "b", "c"]]))),
    Feature("routing", "arrival_minute", "start, legs",
            "Return start plus the sum of nonnegative travel minutes. Clamp each negative leg separately to zero.",
            (((1440, [15, 5]), 1460), ((0, [-1, 2]), 2), ((5, []), 5), ((10, [0]), 10),
             ((3, [4, -10, 2]), 9), ((-1, [2]), 1))),
    Feature("routing", "select_carrier", "carriers, units, allowed",
            "Carriers are (id, capacity, cents). Choose the cheapest allowed carrier with capacity at least units, breaking price ties by id. Return its id or None.",
            ((([("b", 2, 3), ("a", 2, 3)], 2, ["a", "b"]), "a"), (([("x", 1, 0)], 2, ["x"]), None),
             (([("x", 8, 0)], 1, []), None), (([("x", 2, 6), ("y", 2, 5)], 2, ["x", "y"]), "y"),
             (([], 1, ["x"]), None), (([("a", 4, 1), ("b", 5, 2)], 5, ["a", "b"]), "b"))),
)

SCHEDULING = (
    Feature("scheduling", "minute_of_day", "clock",
            "Convert a valid zero-padded 24-hour 'HH:MM' string to minutes since midnight.",
            ((("00:00",), 0), (("08:30",), 510), (("23:59",), 1439), (("12:00",), 720),
             (("01:05",), 65), (("09:01",), 541))),
    Feature("scheduling", "clip_slot", "slot, window",
            "Intersect two half-open minute intervals. Return a (start, end) tuple for positive length, or None.",
            ((((1, 8), (3, 5)), (3, 5)), (((1, 3), (3, 6)), None), (((0, 10), (2, 19)), (2, 10)),
             (((8, 9), (1, 2)), None), (((4, 6), (4, 6)), (4, 6)), (((4, 4), (1, 7)), None))),
    Feature("scheduling", "merge_slots", "slots",
            "Return sorted positive-length half-open intervals as tuples, merging overlap or touching endpoints. Discard zero-length slots.",
            ((([(3, 6), (1, 3)],), [(1, 6)]), (([],), []), (([(1, 2), (3, 4)],), [(1, 2), (3, 4)]),
             (([(1, 6), (2, 3)],), [(1, 6)]), (([(4, 4), (3, 5)],), [(3, 5)]),
             (([(5, 7), (0, 3), (2, 5)],), [(0, 7)]))),
    Feature("scheduling", "first_slot", "slots, ready, duration",
            "Given possibly unordered independent time slots, return the earliest start at or after ready with duration fitting inside one slot, or None.",
            ((([(1, 8), (10, 20)], 4, 4), 4), (([(1, 8), (10, 20)], 5, 4), 10),
             (([(1, 2), (2, 4)], 1, 3), None), (([(12, 20), (4, 8)], 3, 2), 4),
             (([], 1, 5), None), (([(0, 10)], 4, 7), None))),
)

WORKFLOW = (
    Feature("workflow", "can_transition", "current, target",
            "Allowed transitions: new to reserved or cancelled; reserved to dispatched or cancelled; dispatched to delivered. All other transitions are false, including self-transitions.",
            ((("new", "reserved"), True), (("new", "dispatched"), False), (("reserved", "cancelled"), True),
             (("dispatched", "delivered"), True), (("delivered", "cancelled"), False), (("reserved", "reserved"), False))),
    Feature("workflow", "next_action", "state, blocked",
            "Return 'review' if blocked. Otherwise map new to reserve, reserved to dispatch, dispatched to confirm, and every other state to none.",
            ((("new", False), "reserve"), (("reserved", False), "dispatch"), (("dispatched", False), "confirm"),
             (("delivered", False), "none"), (("new", True), "review"), (("cancelled", False), "none"))),
    Feature("workflow", "apply_event", "state, target",
            "Return target only when the documented transition is legal, else return state. Use can_transition if desired. Legal: new→reserved/cancelled; reserved→dispatched/cancelled; dispatched→delivered.",
            ((("new", "reserved"), "reserved"), (("new", "delivered"), "new"), (("reserved", "dispatched"), "dispatched"),
             (("dispatched", "cancelled"), "dispatched"), (("dispatched", "delivered"), "delivered"),
             (("cancelled", "reserved"), "cancelled"))),
    Feature("workflow", "replay_state", "initial, targets",
            "Apply target states in order with apply_event. Invalid choices leave the current state unchanged. Return the final state.",
            ((( "new", ["reserved", "dispatched", "delivered"]), "delivered"), (("new", ["delivered", "reserved"]), "reserved"),
             (("new", []), "new"), (("reserved", ["cancelled", "dispatched"]), "cancelled"),
             (("dispatched", ["reserved", "delivered"]), "delivered"), (("new", ["typo", "cancelled"]), "cancelled"))),
)

LEDGER = (
    Feature("ledger", "unique_events", "rows",
            "Rows are (event_id, day, kind, cents). Retain the first row with each event ID, keeping input order.",
            ((([("a", "d", "charge", 1), ("a", "d", "refund", 2)],), [("a", "d", "charge", 1)]),
             (([],), []), (([("a", "d", "charge", 0)],), [("a", "d", "charge", 0)]),
             (([("b", "d", "charge", 1), ("a", "d", "charge", 2)],), [("b", "d", "charge", 1), ("a", "d", "charge", 2)]),
             (([("x", "a", "charge", 1), ("x", "b", "charge", 2)],), [("x", "a", "charge", 1)]),
             (([("x", "d", "refund", 3), ("x", "d", "refund", 3)],), [("x", "d", "refund", 3)]))),
    Feature("ledger", "daily_totals", "rows",
            "Rows are (event_id, day, kind, cents). Sum charges and subtract refunds by day. Ignore other kinds entirely. Keep days netting to zero. The caller handles duplicate event IDs.",
            ((([("a", "d", "charge", 5), ("b", "d", "refund", 2)],), {"d": 3}), (([],), {}),
             (([("a", "x", "refund", 4)],), {"x": -4}), (([("a", "x", "pending", 4)],), {}),
             (([("a", "d", "charge", 2), ("b", "d", "refund", 2)],), {"d": 0}),
             (([("a", "a", "charge", 1), ("b", "b", "refund", 1)],), {"a": 1, "b": -1}))),
    Feature("ledger", "amount_due", "charges, payment",
            "Sum a list of nonnegative charge cents, subtract total payment cents, and clamp the result to zero.",
            ((([5, 4], 2), 7), (([5], 9), 0), (([], 0), 0), (([], 4), 0), (([3, 4], 7), 0), (([1], 0), 1))),
    Feature("ledger", "cash_report", "rows",
            "Use unique_events then daily_totals. Return {'by_day': totals, 'net': sum of those signed totals}.",
            ((([],), {"by_day": {}, "net": 0}),
             (([("a", "d", "charge", 3)],), {"by_day": {"d": 3}, "net": 3}),
             (([("a", "d", "refund", 3)],), {"by_day": {"d": -3}, "net": -3}),
             (([("a", "d", "charge", 3), ("a", "d", "charge", 3)],), {"by_day": {"d": 3}, "net": 3}),
             (([("a", "d", "charge", 2), ("b", "x", "refund", 1)],), {"by_day": {"d": 2, "x": -1}, "net": 1}),
             (([("a", "d", "pending", 3)],), {"by_day": {}, "net": 0}))),
)

REPORTING = (
    Feature("reporting", "sla_state", "due, delivered, now",
            "If delivered is not None, classify delivery as 'on-time' when delivered <= due and 'late' otherwise. For undelivered orders use 'overdue' if now > due and 'open' otherwise.",
            (((10, 10, 20), "on-time"), ((10, 11, 20), "late"), ((10, None, 11), "overdue"),
             ((10, None, 10), "open"), ((10, None, 2), "open"), ((10, 0, 11), "on-time"))),
    Feature("reporting", "region_summary", "orders",
            "Orders are (region, cents) pairs. Return {region: {'count': int, 'cents': int}} aggregating total count and cents.",
            ((([],), {}), (([("a", 3)],), {"a": {"count": 1, "cents": 3}}),
             (([("a", 2), ("a", 3)],), {"a": {"count": 2, "cents": 5}}),
             (([("x", 0)],), {"x": {"count": 1, "cents": 0}}),
             (([("a", 2), ("b", 3)],), {"a": {"count": 1, "cents": 2}, "b": {"count": 1, "cents": 3}}),
             (([("a", 5), ("a", -5)],), {"a": {"count": 2, "cents": 0}}))),
    Feature("reporting", "top_exceptions", "rows, limit",
            "Rows are (id, severity). Ignore nonpositive severity. Return IDs in descending severity and ascending ID, limited to max(limit, 0) entries.",
            ((([("a", 2), ("b", 4)], 1), ["b"]), (([("b", 1), ("a", 1)], 2), ["a", "b"]),
             (([("a", 0), ("b", -1)], 2), []), (([("a", 1)], 0), []), (([], 3), []),
             (([("b", 1), ("a", 2)], 10), ["a", "b"]))),
    Feature("reporting", "dashboard", "orders, entries",
            "Return {'regions': region_summary(orders), 'cash': cash_report(entries)}. Orders are (region, cents). Ledger entries are (event_id, day, kind, cents).",
            ((([], []), {"regions": {}, "cash": {"by_day": {}, "net": 0}}),
             (([("a", 4)], []), {"regions": {"a": {"count": 1, "cents": 4}}, "cash": {"by_day": {}, "net": 0}}),
             (([], [("x", "d", "charge", 8)]), {"regions": {}, "cash": {"by_day": {"d": 8}, "net": 8}}),
             (([], [("x", "d", "refund", 2)]), {"regions": {}, "cash": {"by_day": {"d": -2}, "net": -2}}),
             (([("q", 0)], []), {"regions": {"q": {"count": 1, "cents": 0}}, "cash": {"by_day": {}, "net": 0}}),
             (([], [("x", "d", "charge", 1), ("x", "d", "charge", 1)]), {"regions": {}, "cash": {"by_day": {"d": 1}, "net": 1}}))),
)

FEATURES = (*ORDERS, *INVENTORY, *QUOTING, *ROUTING, *SCHEDULING, *WORKFLOW, *LEDGER, *REPORTING)
PHASES = (FEATURES[:11], FEATURES[11:22], FEATURES[22:])
