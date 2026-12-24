"""Verify the coding examples, selective bottleneck, and contrastive loss."""

from importlib.util import find_spec
import unittest

from personalization.agent_write_tasks import CUTOFF, REPOSITORIES, history_for, tasks_for_repo


class AgentEpisodeTest(unittest.TestCase):
    def test_each_repository_has_task_matched_negatives(self) -> None:
        for repo in REPOSITORIES:
            with self.subTest(repo=repo.id):
                tasks = tasks_for_repo(repo)
                self.assertEqual(len(tasks), 5)
                self.assertTrue(all(row["date"] < CUTOFF for row in history_for(repo)))
                for task in tasks:
                    self.assertNotIn(repo.id, task["prompt"])
                    self.assertNotIn(task["answer"], task["negative_answers"])
                    self.assertEqual(len(set(task["negative_answers"])), len(task["negative_answers"]))
                verification = next(task for task in tasks if task["id"] == "verification-command")
                self.assertIn(repo.old_verify, verification["negative_answers"])
                self.assertEqual(verification["answer"], repo.verify)


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "requires the model runtime")
class WritePolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        import torch
        from personalization.hypernetwork import Projection
        from personalization.write_policy import SelectiveAdapter

        self.torch = torch
        torch.manual_seed(7)
        self.settings = {
            "width": 8, "latent": 8, "pool": "mean", "rank": 2, "alpha": 4, "bases": 2,
            "write_budget": 1, "infonce_temperature": 0.2,
        }
        self.adapter = SelectiveAdapter([Projection("layer", 4, 5)], self.settings)

    def test_hard_budget_and_gradient_to_skipped_records(self) -> None:
        from personalization.write_policy import bounded_writes

        logits = self.torch.tensor([0.4, -1.0, 2.0, 0.1], requires_grad=True)
        selected, weights = bounded_writes(logits, 2)
        self.assertEqual(selected.tolist(), [True, False, True, False])
        self.assertEqual(weights.tolist(), [1, 0, 1, 0])
        weights.sum().backward()
        self.assertGreater(logits.grad[1].item(), 0)

    def test_skipped_content_cannot_enter_factors_with_mask_fixed(self) -> None:
        from personalization.write_policy import WriteHistory

        torch = self.torch
        with torch.no_grad():
            self.adapter.write_logit.weight.zero_()
            self.adapter.write_logit.bias.fill_(1)
        records = torch.randn(2, 10)
        modified = records.clone()
        modified[1] *= -100
        original = self.adapter(WriteHistory(("kept", "skipped"), records))
        changed = self.adapter(WriteHistory(("kept", "skipped"), modified))
        self.assertEqual(original.selected.tolist(), [True, False])
        self.assertEqual(changed.selected.tolist(), [True, False])
        torch.testing.assert_close(original.summary, changed.summary)
        for before, after in zip(original.factors["layer"], changed.factors["layer"], strict=True):
            torch.testing.assert_close(before, after)

    def test_empty_or_rejected_history_creates_zero_update(self) -> None:
        from personalization.write_policy import WriteHistory

        torch = self.torch
        with torch.no_grad():
            self.adapter.write_logit.weight.zero_()
            self.adapter.write_logit.bias.fill_(-1)
        for history in (WriteHistory((), torch.empty(0, 10)), WriteHistory(("rejected",), torch.ones(1, 10))):
            decision = self.adapter(history)
            self.assertFalse(decision.selected.any())
            up = decision.factors["layer"][1]
            torch.testing.assert_close(up, torch.zeros_like(up))

    def test_info_nce_rewards_matching_the_correct_action(self) -> None:
        torch = self.torch
        with torch.no_grad():
            self.adapter.predict_future.weight.zero_()
            self.adapter.predict_future.bias.zero_()
            self.adapter.predict_future.bias[0] = 1
            self.adapter.encode_answer.weight.copy_(torch.eye(8))
        summary = torch.zeros(4, 10)
        query = torch.zeros(8)
        options = torch.eye(8)[:2]
        aligned = self.adapter.future_loss(summary, query, options)
        mismatched = self.adapter.future_loss(summary, query, options.flip(0))
        self.assertLess(aligned.item(), mismatched.item())

    def test_future_observations_do_not_enter_the_write_candidates(self) -> None:
        from personalization.write_policy import encode_write_history

        records = history_for(REPOSITORIES[0])
        baseline = encode_write_history(records, CUTOFF, self.settings["width"])
        later = {**records[0], "id": "future", "date": CUTOFF, "text": "This did not happen yet."}
        changed = encode_write_history(records + [later], CUTOFF, self.settings["width"])
        self.assertEqual(baseline.ids, changed.ids)
        self.torch.testing.assert_close(baseline.records, changed.records)
