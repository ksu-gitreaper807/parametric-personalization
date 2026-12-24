import inspect
import unittest

import harbor_reference
from personalization.harbor_checks import SCENARIOS, assess
from personalization.harbor_patches import InvalidPatch, validate_patch
from personalization.harbor_tasks import FEATURES, PHASES
from personalization.harbor_windows import ContextWindows, feature_prompt, token_digest, transcript


class HarborHoldoutTests(unittest.TestCase):
    def test_known_good_release_passes_private_cases_and_application_scenarios(self):
        sources = {
            feature.name: validate_patch(feature, inspect.getsource(getattr(harbor_reference, feature.name)))
            for feature in FEATURES
        }
        result = assess(sources)
        self.assertEqual([len(group) for group in PHASES], [11, 11, 10])
        self.assertEqual(len({feature.module for feature in FEATURES}), 8)
        self.assertEqual(len(result["unit"]), 32)
        self.assertEqual(sum(map(sum, result["unit"].values())), 192)
        self.assertEqual(len(result["integration"]), len(SCENARIOS))
        self.assertTrue(all(result["integration"].values()), result["integration"])

    def test_missing_features_are_counted_as_failures(self):
        result = assess({})
        self.assertFalse(any(flag for cases in result["unit"].values() for flag in cases))
        self.assertFalse(any(result["integration"].values()))

    def test_patch_boundary_rejects_access_outside_the_feature_contract(self):
        with self.assertRaises(InvalidPatch):
            validate_patch(FEATURES[0], "def normalize_reference(text):\n    return text.__class__")
        with self.assertRaises(InvalidPatch):
            validate_patch(FEATURES[0], "def normalize_reference(text):\n    import os\n    return text")

    def test_partial_context_does_not_trigger_a_weight_update(self):
        windows = ContextWindows(4)
        self.assertEqual(windows.ingest([1, 2, 3]), [])
        full = windows.ingest([4, 5, 6, 7, 8, 9])
        self.assertEqual([(item.number, item.tokens) for item in full], [(1, [1, 2, 3, 4]), (2, [5, 6, 7, 8])])
        self.assertEqual(full[0].digest, token_digest([1, 2, 3, 4]))
        self.assertEqual(windows.pending, [9])

    def test_generation_uses_public_scaffold_and_context_contains_no_target_definitions(self):
        story = transcript()
        history = "".join(next(story) for _ in range(200))
        for feature in FEATURES:
            prompt = feature_prompt(feature, 1)
            signature = f"def {feature.name}("
            self.assertIn(signature, prompt)
            self.assertIn("class HarborOps", prompt)
            self.assertNotIn(signature, history)
            self.assertNotIn("Known-good feature implementations", prompt)


if __name__ == "__main__":
    unittest.main()
