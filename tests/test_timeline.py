"""Verify dated status transitions and policy-specific adapter versions."""

import json
from pathlib import Path
import unittest

from personalization.timeline import snapshot, versions


ROOT = Path(__file__).resolve().parents[1]


class TimelineTest(unittest.TestCase):
    def test_point_in_time_status_and_publication(self) -> None:
        source = json.loads((ROOT / "data/synthetic-v1.json").read_text())["users"][1]["training"]
        initial = next(row["date"] for row in source if row["id"] == "temporary")
        rows = {row["id"]: row for row in snapshot(source, initial)}
        self.assertEqual(rows["old-day"]["status"], "active")
        self.assertEqual(rows["temporary"]["status"], "active")
        self.assertNotIn("current-day", rows)
        events = [row for row in source if row["id"] in {"secondhand-day", "current-day", "travel-rumor"}]
        states = versions(events, initial, period=3)
        change, later = states[2:]
        self.assertEqual(change["versions"]["drift"], change["date"])
        self.assertEqual(change["versions"]["periodic"], initial)
        self.assertEqual(later["versions"]["periodic"], later["date"])
        self.assertEqual(later["versions"]["drift"], change["date"])
        self.assertEqual(later["versions"]["every"], later["date"])
        old = next(row for row in snapshot(source, later["date"]) if row["id"] == "old-day")
        self.assertEqual(old["status"], "outdated")
