import inspect
import unittest

import harbor_reference
from personalization.harbor_contract_probes import EXTRA_INPUTS, contract_feedback
from personalization.harbor_followup_checks import assess_fresh
from personalization.harbor_memory import PLAYBOOK, PROBES, feature_prompt
from personalization.harbor_policy import CONTRACTS, POLICIES, evaluate, request_for, unchanged_patches
from personalization.harbor_public import probe
from personalization.harbor_tasks import FEATURES


class HarborSelectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release = {item.name: inspect.getsource(getattr(harbor_reference, item.name)) for item in FEATURES}

    def test_public_probes_pass_reference_without_reusing_private_cases(self):
        for item in FEATURES:
            with self.subTest(feature=item.name):
                self.assertNotIn(PROBES[item.name], item.cases)
                self.assertIsNone(probe(self.release, item.name))

    def test_smoke_probe_surfaces_incorrect_behavior(self):
        self.assertEqual(probe({"available_units": "def available_units(on_hand, reserved):\n    return 0"},
                               "available_units"), "Public smoke check returned 0 instead of 9.")

    def test_fresh_scenarios_pass_reference(self):
        results = assess_fresh(self.release)
        self.assertEqual(len(results), 6)
        self.assertTrue(all(results.values()), results)
        trajectories = assess_fresh(self.release, trajectories=True)
        self.assertEqual(len(trajectories), 20)
        self.assertTrue(all(trajectories.values()), trajectories)
        confirmation = assess_fresh(self.release, confirmation=True)
        self.assertEqual(len(confirmation), 30)
        self.assertTrue(all(confirmation.values()), confirmation)

    def test_contract_repair_probes_pass_reference_and_use_distinct_inputs(self):
        for item in FEATURES:
            with self.subTest(feature=item.name):
                hidden_inputs = [args for args, _ in item.cases]
                self.assertTrue(all(args not in hidden_inputs for args in EXTRA_INPUTS[item.name]))
                checks = contract_feedback(item.name, self.release[item.name])
                self.assertEqual(len(checks), 3)
                self.assertTrue(all(check["passed"] for check in checks), checks)

    def test_only_retrieval_uses_the_maintenance_record(self):
        lessons = {item.module: item for item in PLAYBOOK}
        names = {item.name for item in FEATURES}
        for item in FEATURES:
            lesson = lessons[item.module]
            short, long = feature_prompt(item, None), feature_prompt(item, lesson)
            self.assertIn(lesson.guide, long)
            self.assertNotIn(lesson.guide, short)
            self.assertTrue(long.startswith(short.removesuffix("\nReturn the requested implementation.")))
            self.assertFalse(any(exercise.signature.split("(")[0] in names for exercise in lesson.exercises))

    def test_policy_rules_change_application_outcomes(self):
        for policy, opposite in (POLICIES, POLICIES[::-1]):
            patches = {
                "normalize_reference": f"def normalize_reference(text):\n    return {policy.separator!r}.join(text.upper().split())",
                "service_level": "def service_level(priority, distance_km):\n"
                f"    return ('express' if distance_km <= {policy.express_limit} else 'priority') if priority else 'standard'",
                "billable_grams": f"def billable_grams(actual, volumetric):\n    step = {policy.weight_step}\n"
                "    return ((max(0, actual, volumetric) + step - 1) // step) * step",
                "arrival_minute": "def arrival_minute(start, legs):\n"
                f"    return start + sum(max(0, leg) for leg in legs) + ({policy.preparation} if legs else 0)",
            }
            assembled = {**unchanged_patches(), **patches}
            matched = evaluate(assembled, policy)
            swapped = evaluate(assembled, opposite)
            self.assertEqual(sum(map(sum, matched["units"].values())), 20)
            self.assertEqual(sum(matched["integration"]), 8)
            self.assertFalse(any(swapped["integration"]))
            for name in CONTRACTS:
                self.assertTrue(request_for(name, policy).startswith(request_for(name).removesuffix(
                    "\nReturn the requested implementation."
                )))


if __name__ == "__main__":
    unittest.main()
