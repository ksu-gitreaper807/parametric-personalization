"""Check the evidence packer, new task coverage, and all-or-nothing gate."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from personalization.compact_memory import compact_prompt
from personalization.compact_tasks import tasks_for
from personalization.evaluation import evaluation_prompt
from personalization.joint_results import PROTECTED, joint_gate, recovered_correct
from personalization.memory import UserMemory


ROOT = Path(__file__).resolve().parents[1]


class JointStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dataset = json.loads((ROOT / "data" / "synthetic-v1.json").read_text())
        cls.user = dataset["users"][0]

    def test_heldout_choices_use_new_domains_and_dates(self) -> None:
        earlier_domains = {
            task["domain"] for task in self.user["test"] + self.user["validation"]
        } | {row["decision"]["domain"] for row in self.user["training"] if "decision" in row}
        tasks = tasks_for(self.user)
        self.assertEqual(len(tasks), 6)
        self.assertTrue(all(task["date"] > self.user["test"][-1]["date"] for task in tasks))
        self.assertTrue(all(task["domain"] not in earlier_domains for task in tasks if task["options"]))
        november = tasks_for(self.user, "november")
        october_domains = {task["domain"] for task in tasks if task["options"]}
        self.assertTrue(all(task["date"] > tasks[-1]["date"] for task in november))
        self.assertTrue(all(task["domain"] not in earlier_domains | october_domains for task in november if task["options"]))

    def test_shared_format_uses_the_baseline_instructions(self) -> None:
        task = tasks_for(self.user, "november")[0]
        baseline = evaluation_prompt(task, "sample entry")
        compact, _ = compact_prompt(task, UserMemory(self.user["training"]), 6, "shared")
        prefix = "\n\nHistorical records for this person:\n"
        self.assertEqual(baseline.split(prefix)[0], compact.split(prefix)[0])
        self.assertEqual(baseline.split("\n\nQuery:")[1], compact.split("\n\nQuery:")[1])

    def test_prompt_preserves_selected_evidence_and_ignores_answer_key(self) -> None:
        task = tasks_for(self.user)[0]
        memory = UserMemory(self.user["training"])
        prompt, ids = compact_prompt(task, memory, 6)
        changed_prompt, _ = compact_prompt({**task, "answer": "UNRELATED_SECRET"}, memory, 6)
        self.assertEqual(prompt, changed_prompt)
        self.assertEqual(ids[:2], ["primary", "secondary"])
        self.assertLessEqual(len(ids), 3)
        self.assertIn(self.user["training"][0]["text"], prompt)
        future_row = {**self.user["training"][0], "date": "2099-01-01", "text": "FUTURE_CONTENT"}
        future_memory = UserMemory([future_row, *self.user["training"][1:]])
        self.assertNotIn("FUTURE_CONTENT", compact_prompt(task, future_memory, 6)[0])

    def test_gate_requires_improvement_beyond_output_format(self) -> None:
        baseline = {
            "input_tokens": 40, "cuda_seconds": 2.0, "request_seconds": 2.5, "strict": 8, "recovered": 10,
            "by_metric": {metric: {"recovered": 2} for metric in PROTECTED},
        }
        candidate = {**baseline, "input_tokens": 30, "cuda_seconds": 1.9, "request_seconds": 2.4,
                     "strict": 10, "recovered": 10}
        self.assertEqual(joint_gate(baseline, candidate), {"context": True, "compute": True, "answers": False})
        candidate["recovered"] += 1
        self.assertTrue(all(joint_gate(baseline, candidate).values()))
        upstream_regression = deepcopy(candidate)
        upstream_regression["by_metric"]["factual_recall"]["recovered"] = 1
        self.assertFalse(joint_gate(baseline, upstream_regression)["answers"])

    def test_answer_recovery_keeps_content_separate_from_json(self) -> None:
        malformed = {"parsed": False, "response": '{"answer":"Friday","reasoning":"missing close', "expected": "Friday"}
        self.assertTrue(recovered_correct(malformed))
        self.assertFalse(recovered_correct({**malformed, "expected": "Monday"}))
        self.assertTrue(recovered_correct({"parsed": True, "answer": "option b", "expected": "B"}))
        abstention = {"parsed": False, "response": '{"answer": null}', "expected": "Unknown"}
        self.assertTrue(recovered_correct(abstention))
        self.assertFalse(recovered_correct({**abstention, "expected": "Tuesday"}))
