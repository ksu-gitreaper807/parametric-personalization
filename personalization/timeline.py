"""Project a synthetic history to a date and schedule adapter publications."""

from datetime import date, timedelta


POLICIES = ("every", "periodic", "drift", "generated")


def day_after(value: str, days: int = 1) -> str:
    return (date.fromisoformat(value) + timedelta(days=days)).isoformat()


def snapshot(history: list[dict], through: str) -> list[dict]:
    """Use only status transitions knowable by the end of the requested date."""
    events = {row["id"]: row for row in history}
    change = events["current-day"]["date"]
    expiration = day_after(events["temporary"]["date"], 2)
    result = []
    for row in history:
        if row["date"] > through:
            continue
        status = row["status"]
        if row["id"] == "old-day" and through < change:
            status = "active"
        if row["id"] == "secondhand-day" and through < change:
            status = "uncertain"
        if row["id"] == "temporary" and through < expiration:
            status = "active"
        result.append({**row, "status": status})
    return result


def versions(events: list[dict], initial: str, period: int) -> list[dict]:
    """Share identical histories across gradient-based publication policies."""
    if period < 1 or events != sorted(events, key=lambda row: row["date"]):
        raise ValueError("A positive update period and chronological events are required.")
    active = dict.fromkeys(POLICIES, initial)
    result = [{"date": initial, "event": "initial", "versions": dict(active)}]
    for index, event in enumerate(events, start=1):
        stamp = event["date"]
        active["every"] = stamp
        active["generated"] = stamp
        if index % period == 0:
            active["periodic"] = stamp
        if event["id"] == "current-day" and event["source"] == "observed" and event["status"] == "active":
            active["drift"] = stamp
        result.append({"date": stamp, "event": event["id"], "versions": dict(active)})
    return result
