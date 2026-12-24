"""Reject incomparable prompts and contaminated no-history conditions."""

import unittest

from personalization.analysis import audit


class AnalysisTest(unittest.TestCase):
    def test_prompt_and_memory_contamination_are_detected(self) -> None:
        row = {"user_id": "user-01", "task_id": "case", "expected": "A", "prompt_sha256": "same",
               "retrieved_ids": []}
        baseline = {**row, "arm": "A", "adapter_user_id": None}
        adapted = {**row, "arm": "C", "adapter_user_id": "user-01"}
        run = {"metrics": {"A": {}, "C": {}}, "rows": [baseline, adapted]}
        self.assertEqual(len(audit(run)), 1)
        with self.assertRaisesRegex(ValueError, "Inference prompts differ"):
            audit({**run, "rows": [baseline, {**adapted, "prompt_sha256": "different"}]})
        with self.assertRaisesRegex(ValueError, "Unexpected history"):
            audit({**run, "rows": [baseline, {**adapted, "retrieved_ids": ["primary"]}]})
