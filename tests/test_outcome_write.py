"""Check executable teaching outcomes and the derived record loss."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from personalization.outcome_checks import EXAMPLE_FILE, check_action, fixture_path, write_utility
from personalization.outcome_tasks import FRESH_REPOS, REPOS, TEST_REPOS, TRAIN_REPOS, VALIDATION_REPOS, action_prompt, events, paraphrased_training_events, suite_command


class OutcomeFixtureTest(unittest.TestCase):
    def test_suites_really_distinguish_current_and_legacy_commands(self) -> None:
        repo = TEST_REPOS[0]
        current = check_action(repo, "verify", repo.verify)
        legacy = check_action(repo, "verify", suite_command(repo.legacy_suite))
        self.assertTrue(current.ok)
        self.assertEqual(current.tests_ran, 2)
        self.assertFalse(legacy.ok)
        self.assertEqual(legacy.tests_ran, 1)

    def test_patching_the_decoy_leaves_the_real_regression(self) -> None:
        repo = TEST_REPOS[1]
        good = check_action(repo, "implementation", repo.implementation)
        decoy = check_action(repo, "implementation", EXAMPLE_FILE)
        self.assertTrue(good.ok)
        self.assertFalse(decoy.ok)
        self.assertEqual(decoy.tests_ran, 2)

    def test_unregistered_command_never_reaches_subprocess(self) -> None:
        repo = TEST_REPOS[2]
        with patch("personalization.outcome_checks.subprocess.run") as spawn:
            self.assertFalse(check_action(repo, "verify", repo.verify + " extra").ok)
            self.assertFalse(check_action(repo, "verify", "python -m compileall .").ok)
        spawn.assert_not_called()

    def test_artifacts_and_abstention_have_separate_checks(self) -> None:
        repo = TEST_REPOS[3]
        self.assertTrue(check_action(repo, "report", repo.report).ok)
        self.assertFalse(check_action(repo, "report", "scratch/verify.json").ok)
        self.assertTrue(check_action(repo, "filter", "Unknown").ok)
        self.assertFalse(check_action(repo, "filter", f"test_{repo.key}_quick").ok)

    def test_fixture_paths_are_bounded(self) -> None:
        with TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                fixture_path(Path(root), "../outside")

    def test_splits_hold_out_all_literal_paths_and_checks(self) -> None:
        self.assertEqual(set(TRAIN_REPOS + VALIDATION_REPOS + TEST_REPOS), set(REPOS))
        for repo in TEST_REPOS:
            for attribute in ("implementation", "verify", "report"):
                self.assertNotIn(getattr(repo, attribute), {getattr(other, attribute) for other in TRAIN_REPOS})
            observed = [item.key for item in events(repo) if write_utility(repo, item).ok]
            self.assertEqual(observed, ["implementation", "report", "workflow", "current"])
        self.assertNotIn(TEST_REPOS[0].verify, action_prompt("Which check should I run?"))

    def test_paraphrasing_preserves_executed_outcome_targets(self) -> None:
        repo = TRAIN_REPOS[0]
        ordinary, paraphrased = events(repo), paraphrased_training_events(repo)
        self.assertTrue(any(first.text != second.text for first, second in zip(ordinary, paraphrased, strict=True)))
        for first, second in zip(ordinary, paraphrased, strict=True):
            self.assertEqual((first.key, first.action_type, first.action), (second.key, second.action_type, second.action))
            self.assertEqual(write_utility(repo, first), write_utility(repo, second))
        self.assertTrue(set(FRESH_REPOS).isdisjoint(REPOS))


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "requires the model runtime")
class OutcomeGateTest(unittest.TestCase):
    def test_validation_can_recover_a_useful_subzero_score(self) -> None:
        import torch
        from personalization.outcome_gate import OutcomeEpisode, calibrate_gate
        from personalization.write_policy import WriteHistory, bounded_writes

        class FixedGate:
            budget = 2

            def __call__(self, history):
                return history.records

        gate = FixedGate()
        scores = torch.tensor([0.8, -0.3, -0.9])
        episode = OutcomeEpisode(WriteHistory(("good", "reworded", "bad"), scores), torch.tensor([1, 1, 0]), ())
        threshold = calibrate_gate(gate, [episode])
        selected, _ = bounded_writes(scores - threshold, gate.budget)
        self.assertEqual(selected.tolist(), [True, True, False])

    def test_contrastive_loss_ranks_verified_above_failed_actions(self) -> None:
        import torch
        from personalization.outcome_gate import contrastive_write_loss, episode_for

        episode = episode_for(TRAIN_REPOS[0], 24)
        index = {key: idx for idx, key in enumerate(episode.history.ids)}
        self.assertIn((index["current"], (index["legacy"], index["temporary"])), episode.contrasts)
        self.assertTrue(all(episode.labels[negative] == 0
                            for _, negatives in episode.contrasts for negative in negatives))
        aligned = torch.where(episode.labels.bool(), 2.0, -2.0).requires_grad_()
        loss = contrastive_write_loss(aligned, episode.contrasts, 0.35)
        reversed_scores = contrastive_write_loss(-aligned, episode.contrasts, 0.35)
        self.assertLess(loss.item(), reversed_scores.item())
        loss.backward()
        self.assertLess(aligned.grad[index["current"]].item(), 0)
        self.assertGreater(aligned.grad[index["legacy"]].item(), 0)

    def test_direct_writer_updates_only_adapter_tensors(self) -> None:
        import torch
        from torch import nn
        from personalization.hypernetwork import Projection, use_generated_adapter
        from personalization.literal_writer import LiteralWriter

        model = nn.Sequential(nn.Linear(4, 4, bias=False)).requires_grad_(False)
        before = model[0].weight.detach().clone()
        writer = LiteralWriter([Projection("0", 4, 4)], rank=2)
        values = torch.ones((1, 4))
        expected = torch.zeros_like(values)
        with use_generated_adapter(model, writer.factors(), 2.0):
            loss = (model(values) - expected).square().mean()
            loss.backward()
        torch.optim.SGD(writer.parameters(), lr=0.1).step()
        torch.testing.assert_close(model[0].weight, before)
        self.assertGreater(writer.up[0].abs().sum().item(), 0)

    def test_steady_state_merge_matches_hooks_and_restores_parameter(self) -> None:
        import torch
        from torch import nn
        from personalization.hypernetwork import use_generated_adapter
        from personalization.literal_writer import merged_weights

        model = nn.Sequential(nn.Linear(4, 3)).requires_grad_(False)
        original = model[0].weight
        values = torch.randn(2, 4)
        factors = {"0": (torch.randn(2, 4), torch.randn(3, 2))}
        before = model(values)
        with use_generated_adapter(model, factors, 0.5):
            hooked = model(values)
        with merged_weights(model, factors, 0.5):
            torch.testing.assert_close(model(values), hooked)
        self.assertIs(model[0].weight, original)
        torch.testing.assert_close(model(values), before)
