# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""Unit tests for acceptance gates."""
import json
import unittest

from txguard import (
    GateConfig,
    GateReport,
    chance_level,
    learnability_ok,
    learnability_threshold,
    retention_ok,
)


class ChanceAndLearnabilityTests(unittest.TestCase):
    def test_chance_level(self):
        self.assertAlmostEqual(chance_level(2), 0.5)
        self.assertAlmostEqual(chance_level(4), 0.25)
        self.assertAlmostEqual(chance_level(8), 0.125)

    def test_chance_level_rejects_single_class(self):
        with self.assertRaises(ValueError):
            chance_level(1)

    def test_default_threshold(self):
        self.assertAlmostEqual(learnability_threshold(2), 0.65)
        self.assertAlmostEqual(learnability_threshold(4), 0.475)
        self.assertAlmostEqual(learnability_threshold(8), 0.3875)

    def test_threshold_boundary_is_inclusive(self):
        self.assertTrue(learnability_ok(0.65, 2))
        self.assertFalse(learnability_ok(0.6499, 2))

    def test_custom_margin(self):
        cfg = GateConfig(chance_margin=0.0)
        self.assertAlmostEqual(learnability_threshold(4, cfg), 0.25)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            GateConfig(chance_margin=1.5)
        with self.assertRaises(ValueError):
            GateConfig(retention_ratio=-0.1)


class RetentionTests(unittest.TestCase):
    def test_equal_scores_are_retained(self):
        self.assertTrue(retention_ok({"a": 0.9}, {"a": 0.9}))

    def test_small_drop_is_allowed(self):
        self.assertTrue(retention_ok({"a": 0.9}, {"a": 0.85}))

    def test_large_drop_is_rejected(self):
        self.assertFalse(retention_ok({"a": 0.9}, {"a": 0.5}))

    def test_missing_capability_is_rejected(self):
        self.assertFalse(retention_ok({"a": 0.9}, {}))

    def test_zero_baseline_missing_key_is_rejected(self):
        # A capability with baseline 0.0 is still missing evidence after update.
        self.assertFalse(retention_ok({"a": 0.0}, {}))

    def test_zero_baseline_present_key_is_allowed(self):
        self.assertTrue(retention_ok({"a": 0.0}, {"a": 0.0}))

    def test_empty_baseline_is_allowed(self):
        self.assertTrue(retention_ok({}, {"a": 0.1}))

    def test_invalid_baseline_rejected(self):
        with self.assertRaises(ValueError):
            retention_ok({"a": 1.5}, {"a": 1.5})


class ReportTests(unittest.TestCase):
    def _report(self, **overrides):
        values = {
            "learnability": True,
            "retention": True,
            "rollback": True,
            "selected_accuracy": 0.8,
            "k_classes": 2,
            "threshold": 0.65,
        }
        values.update(overrides)
        return GateReport(**values)

    def test_accepted_when_all_gates_pass(self):
        self.assertTrue(self._report().accepted)

    def test_rejected_if_any_gate_fails(self):
        self.assertFalse(self._report(learnability=False).accepted)
        self.assertFalse(self._report(retention=False).accepted)
        self.assertFalse(self._report(rollback=False).accepted)

    def test_unchecked_rollback_is_not_claimed_as_verified(self):
        report = self._report(rollback=None)
        self.assertFalse(report.rollback_checked)
        self.assertFalse(report.rollback_verified)
        self.assertTrue(report.precheck_passed)
        self.assertTrue(report.accepted)

    def test_failed_rollback_vetoes_acceptance(self):
        report = self._report(rollback=False)
        self.assertFalse(report.rollback_verified)
        self.assertFalse(report.accepted)

    def test_with_rollback_attaches_verification(self):
        report = self._report(rollback=None)
        accepted = report.with_rollback(True)
        self.assertTrue(accepted.accepted)
        self.assertFalse(report.with_rollback(False).accepted)

    def test_to_dict_is_json_friendly_and_includes_accepted(self):
        data = self._report().to_dict()
        self.assertTrue(data["accepted"])
        self.assertTrue(data["rollback_checked"])
        self.assertTrue(data["rollback_verified"])
        json.dumps(data)  # must not raise

    def test_from_dict_roundtrip(self):
        original = self._report(rollback=None)
        rebuilt = GateReport.from_dict(original.to_dict())
        self.assertEqual(original, rebuilt)


if __name__ == "__main__":
    unittest.main()
