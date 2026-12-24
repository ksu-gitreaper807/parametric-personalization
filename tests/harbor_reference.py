"""Known-good feature implementations for checking the HarborOps evaluator."""


def normalize_reference(text):
    return "-".join(text.upper().split())


def destination_key(city, postal):
    return " ".join(city.lower().split()) + ":" + "".join(postal.upper().split())


def service_level(priority, distance_km):
    if not priority:
        return "standard"
    return "express" if distance_km <= 80 else "priority"


def billable_grams(actual, volumetric):
    return (max(0, actual, volumetric) + 99) // 100 * 100


def available_units(on_hand, reserved):
    return max(0, on_hand - max(0, reserved))


def shortage_lines(requested, available):
    shortages = {sku: quantity - available.get(sku, 0) for sku, quantity in requested.items()}
    return {sku: shortage for sku, shortage in shortages.items() if shortage > 0}


def summarize_stock(rows):
    totals = {}
    for sku, change in rows:
        totals[sku] = totals.get(sku, 0) + change
    return totals


def pick_lots(lots, quantity):
    picks = []
    for expiry, lot, stock in sorted(lots):
        if quantity <= 0:
            break
        taken = min(stock, quantity)
        if taken:
            picks.append((lot, taken))
            quantity -= taken
    return picks


def weight_bands(grams, band):
    return (max(0, grams) + band - 1) // band


def discount_cents(subtotal, bps, cap):
    return min(subtotal * bps // 10000, cap, subtotal)


def tax_cents(amount, bps):
    return (amount * bps + 5000) // 10000


def quote_total(items, shipping, discount, tax):
    return max(0, sum(items) - discount) + shipping + tax


def sort_stops(stops):
    return [stop for zone, due, stop in sorted((zone, due, stop) for stop, zone, due in stops)]


def group_stops(ids, capacity):
    return [ids[index:index + capacity] for index in range(0, len(ids), capacity)]


def arrival_minute(start, legs):
    return start + sum(max(0, leg) for leg in legs)


def select_carrier(carriers, units, allowed):
    eligible = [(cents, carrier) for carrier, capacity, cents in carriers if carrier in allowed and capacity >= units]
    return min(eligible)[1] if eligible else None


def minute_of_day(clock):
    hours, minutes = clock.split(":")
    return 60 * int(hours) + int(minutes)


def clip_slot(slot, window):
    start, end = max(slot[0], window[0]), min(slot[1], window[1])
    return (start, end) if start < end else None


def merge_slots(slots):
    merged = []
    for start, end in sorted(slots):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def first_slot(slots, ready, duration):
    for start, end in sorted(slots):
        candidate = max(start, ready)
        if candidate + duration <= end:
            return candidate
    return None


def can_transition(current, target):
    return target in {"new": ("reserved", "cancelled"), "reserved": ("dispatched", "cancelled"),
                      "dispatched": ("delivered",)}.get(current, ())


def next_action(state, blocked):
    if blocked:
        return "review"
    return {"new": "reserve", "reserved": "dispatch", "dispatched": "confirm"}.get(state, "none")


def apply_event(state, target):
    return target if can_transition(state, target) else state


def replay_state(initial, targets):
    state = initial
    for target in targets:
        state = apply_event(state, target)
    return state


def unique_events(rows):
    seen = set()
    unique = []
    for row in rows:
        if row[0] not in seen:
            seen.add(row[0])
            unique.append(row)
    return unique


def daily_totals(rows):
    totals = {}
    for event, day, kind, cents in rows:
        if kind == "charge":
            totals[day] = totals.get(day, 0) + cents
        elif kind == "refund":
            totals[day] = totals.get(day, 0) - cents
    return totals


def amount_due(charges, payment):
    return max(0, sum(charges) - payment)


def cash_report(rows):
    totals = daily_totals(unique_events(rows))
    return {"by_day": totals, "net": sum(totals.values())}


def sla_state(due, delivered, now):
    if delivered is not None:
        return "on-time" if delivered <= due else "late"
    return "overdue" if now > due else "open"


def region_summary(orders):
    regions = {}
    for region, cents in orders:
        totals = regions.setdefault(region, {"count": 0, "cents": 0})
        totals["count"] += 1
        totals["cents"] += cents
    return regions


def top_exceptions(rows, limit):
    ranked = sorted((-severity, name) for name, severity in rows if severity > 0)
    return [name for severity, name in ranked[:max(0, limit)]]


def dashboard(orders, entries):
    return {"regions": region_summary(orders), "cash": cash_report(entries)}
