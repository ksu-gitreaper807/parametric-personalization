"""Verify synthetic split integrity and evaluation behavior."""

import json
from pathlib import Path
import unittest

from personalization.dataset import build_dataset
from personalization.evaluation import aggregate, evaluation_prompt, score_response


ROOT = Path(__file__).resolve().parents[1]


class SyntheticDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config = json.loads((ROOT / "configs/synthetic-v1.json").read_text())
        cls.dataset = build_dataset(config)

    def test_checked_in_data_is_reproducible(self) -> None:
        self.assertEqual(self.dataset, json.loads((ROOT / "data/synthetic-v1.json").read_text()))

    def test_splits_are_temporal_and_domains_disjoint(self) -> None:
        for user in self.dataset["users"]:
            history, validation, test = (user[key] for key in ("training", "validation", "test"))
            self.assertLess(max(row["date"] for row in history), min(row["date"] for row in validation))
            self.assertLess(max(row["date"] for row in validation), min(row["date"] for row in test))
            train_domains = {row["decision"]["domain"] for row in history if "decision" in row}
            val_domains = {row["domain"] for row in validation}
            test_domains = {row["domain"] for row in test}
            self.assertTrue(train_domains.isdisjoint(val_domains | test_domains))
            self.assertTrue(val_domains.isdisjoint(test_domains))
            prompt_text = json.dumps(history).casefold()
            for term in ("matrix multiplication", "occupancy", "cache simulator", "rest api"):
                self.assertNotIn(term, prompt_text)
            self.assertEqual({row["status"] for row in history}, {"active", "outdated", "contradictory", "uncertain"})
            self.assertEqual({row["source"] for row in history}, {"observed", "inferred"})

    def test_identical_user_blind_prompts_with_different_ground_truth(self) -> None:
        users = self.dataset["users"]
        demo = [next(row for row in user["test"] if row["id"] == "project-choice") for user in users]
        self.assertEqual(len({evaluation_prompt(task) for task in demo}), 1)
        self.assertEqual({task["answer"] for task in demo}, {"A", "B", "C"})
        self.assertEqual(demo[1]["answer"], "C")
        self.assertIn("Production REST API platform", demo[1]["options"]["A"])
        self.assertIn("set-associative", demo[1]["options"]["B"])
        self.assertIn("occupancy analysis", demo[1]["options"]["C"])

    def test_scores_are_separate_and_malformed_is_incorrect(self) -> None:
        test = self.dataset["users"][0]["test"]
        demo = test[0]
        calibration = next(task for task in test if task["metric"] == "calibration")
        response = json.dumps({"answer": demo["answer"], "reasoning": "reason", "observations": [],
                               "assumptions": ["uncertain"]})
        score = score_response(demo, response)
        self.assertTrue(score["fields_present"])
        metrics = aggregate([score, score_response(calibration, "Unknown")])
        self.assertEqual(metrics["preference_prediction"]["accuracy"], 1)
        self.assertEqual(metrics["calibration"]["parse_failures"], 1)
        self.assertEqual(metrics["calibration"]["accuracy"], 0)


if __name__ == "__main__":
    unittest.main()
