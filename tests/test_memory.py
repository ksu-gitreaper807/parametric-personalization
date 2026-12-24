"""Verify retrieval of dated evidence and preservation of provenance."""

import json
from pathlib import Path
import unittest

from personalization.memory import UserMemory, render_memory


ROOT = Path(__file__).resolve().parents[1]


class UserMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dataset = json.loads((ROOT / "data/synthetic-v1.json").read_text())
        cls.user = dataset["users"][1]
        cls.memory = UserMemory(cls.user["training"])

    def retrieve(self, task_id: str) -> list[dict]:
        task = next(task for task in self.user["test"] if task["id"] == task_id)
        return self.memory.retrieve(task["prompt"], task["date"], 6)

    def test_retrieves_active_fact_and_uncertain_statement(self) -> None:
        self.assertEqual(self.retrieve("notebook-codename")[0]["id"], "codename")
        self.assertIn("inferred | uncertain", render_memory(self.retrieve("travel-preference")))

    def test_recent_preference_outweighs_conflicting_and_outdated_evidence(self) -> None:
        ids = [row["id"] for row in self.retrieve("current-planning-day")]
        self.assertEqual(ids[0], "current-day")
        self.assertIn("old-day", ids)
        as_of = next(row["date"] for row in self.user["training"] if row["id"] == "current-day")
        earlier = self.memory.retrieve("Preference for planning sessions", as_of, 6)
        self.assertNotIn("current-day", {row["id"] for row in earlier})

    def test_held_out_project_retrieves_stable_evidence(self) -> None:
        self.assertTrue({"primary", "secondary"} <= {row["id"] for row in self.retrieve("project-choice")})
