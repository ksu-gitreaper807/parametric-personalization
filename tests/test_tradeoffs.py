"""Exercise the paired cost and quality calculations."""

import json
from pathlib import Path
import unittest

from personalization.analysis import audit
from personalization.tradeoffs import make_report, paired_comparison, quality_rows


ROOT = Path(__file__).resolve().parents[1]


class TradeoffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.run_data = json.loads((ROOT / "benchmarks" / "sft-v1-test.json").read_text())
        cls.cases = audit(cls.run_data)

    def test_context_saving_does_not_imply_a_faster_request(self) -> None:
        paired = paired_comparison(self.cases, "C", "D")
        self.assertEqual(paired["median_tokens_saved"], 263)
        self.assertEqual(paired["choice_cases"], 36)
        self.assertLess(paired["median_choice_ms_delta"], 0)
        self.assertGreater(paired["median_seconds_delta"], 0)

    def test_retrieval_and_hybrid_fact_gap_is_a_format_failure(self) -> None:
        retrieval = quality_rows([case["B"] for case in self.cases.values()])
        hybrid = quality_rows([case["D"] for case in self.cases.values()])
        self.assertEqual(retrieval["raw_facts"], 6)
        self.assertEqual(hybrid["raw_facts"], 6)
        self.assertEqual((retrieval["strict"], hybrid["strict"]), (42, 40))
        comparison = paired_comparison(self.cases, "B", "D")
        self.assertEqual((comparison["wins"], comparison["ties"], comparison["losses"]), (2, 58, 0))

    def test_report_keeps_cost_and_success_readouts_separate(self) -> None:
        report = make_report(self.run_data)
        self.assertIn("15,437 prompt tokens", report)
        self.assertIn("66.5% of D's input tokens", report)
        self.assertIn("Median choice-forward delta", report)
        self.assertIn("| B | 42/60 | 58/60 | 42/60 | 20/36 | 6/6 |", report)
