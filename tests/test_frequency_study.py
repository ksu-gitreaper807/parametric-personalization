"""Verify trusted mention counts, bounded app actions and confusion metrics."""

from dataclasses import replace
from importlib.util import find_spec
import unittest

from personalization.frequency_app import (
    CONFIRM_REPOS, DEV_REPOS, TEST_REPOS, action_menu_prompt, cases_for, distinct_history, frequency_weight, full_history,
    mention_count,
)
from personalization.frequency_metrics import Arm, classification, joint_gate
from personalization.outcome_checks import check_action


class FrequencyAppTest(unittest.TestCase):
    def test_counts_are_per_eligible_observation_and_literal_claim(self) -> None:
        repo = DEV_REPOS[0]
        records = full_history(repo)
        current = next(event for event in distinct_history(repo) if event.key == "current")
        original = mention_count(current, records)
        extras = [
            current, replace(current, key="future", date="2026-01-02"),
            replace(current, key="unverified", source="inferred"),
            replace(current, key="wrong", action=current.action + " --other"),
            replace(current, key="legacy"),
        ]
        self.assertEqual(mention_count(current, records + extras), original)
        self.assertEqual(mention_count(current, records + [replace(current, key="new-confirmation")]), original + 1)

    def test_strength_increases_only_up_to_the_cap(self) -> None:
        self.assertEqual([frequency_weight(count, 0.5, 1, 3) for count in (1, 2, 4, 8)], [0.5, 1, 2, 3])
        self.assertEqual(frequency_weight(1, 0.7, 0, 2), frequency_weight(8, 0.7, 0, 2))
        with self.assertRaises(ValueError):
            frequency_weight(0, 1, 0.5, 3)

    def test_fixtures_accept_one_action_without_role_labels_in_prompt(self) -> None:
        self.assertTrue(set(DEV_REPOS).isdisjoint(TEST_REPOS))
        self.assertTrue(set(CONFIRM_REPOS).isdisjoint((*DEV_REPOS, *TEST_REPOS)))
        repo = TEST_REPOS[0]
        cases = cases_for(repo)
        self.assertEqual(len(cases), 15)
        for case in cases:
            self.assertEqual(sum(check_action(repo, case.concept, choice.value).ok for choice in case.choices), 1)
            self.assertNotIn("expected_role", action_menu_prompt(case))
            self.assertNotIn("legacy-check", action_menu_prompt(case))

    def test_fallback_depends_on_available_weights(self) -> None:
        fallback = Arm("hybrid-fallback", 2, 0.65, 0.5, "typed", "missing")
        self.assertEqual(fallback.retrieval_budget("verify", {"verify", "report"}), 0)
        self.assertEqual(fallback.retrieval_budget("filter", {"verify", "report"}), 2)
        self.assertEqual(replace(fallback, retrieval_scope="always").retrieval_budget("verify", {"verify"}), 2)

    def test_metrics_show_wrong_class_predictions_and_charge_for_gpu_latency(self) -> None:
        request = {"verified": True, "gpu_seconds": 1, "request_seconds": 2, "input_tokens": 20}
        rows = [
            {**request, "expected_role": "active", "predicted_role": "active"},
            {**request, "expected_role": "active", "predicted_role": "retired", "verified": False},
            {**request, "expected_role": "abstain", "predicted_role": "active", "verified": False},
        ]
        scores = classification(rows)
        self.assertEqual(scores["labels"], ["abstain", "active", "retired"])
        self.assertEqual(scores["confusion"], [[0, 1, 0], [0, 1, 1], [0, 0, 0]])
        self.assertAlmostEqual(scores["macro_f1"], 0.25)
        modified = {**scores, "macro_f1": 0.4, "verified": 2, "input_tokens": 20, "request_seconds": 3}
        self.assertEqual(joint_gate(modified, scores), (True, False, True))


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "requires the model runtime")
class FrequencyCompositionTest(unittest.TestCase):
    def test_dose_loss_penalizes_confidence_loss_at_higher_weight(self) -> None:
        import torch
        from personalization.frequency_model import dose_loss

        labels = torch.tensor([0])
        low = torch.tensor([[3.0, 1.0]])
        high = torch.tensor([[2.0, 1.0]], requires_grad=True)
        self.assertGreater(dose_loss(low, high, labels, 0.3).item(), dose_loss(low, high, labels, 0).item())
        dose_loss(low, high, labels, 0.3).backward()
        self.assertLess(high.grad[0, 0].item(), 0)

    def test_merge_is_weighted_sum_of_independent_components(self) -> None:
        import torch
        from personalization.frequency_model import Component, compose

        down = torch.tensor([[2.0, 1.0]])
        up = torch.tensor([[1.0], [3.0]])
        first = Component("verify", 4, 2, {"layer": (down, up)})
        second = Component("report", 1, 1, {"layer": (-down, up)})
        actual_down, actual_up = compose([first, second], 0.5, 1, 2)["layer"]
        expected = 4 * (up @ down) + 0.5 * (up @ -down)
        torch.testing.assert_close(actual_up @ actual_down, expected)
