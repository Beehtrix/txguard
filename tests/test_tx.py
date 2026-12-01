# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 TxGuard contributors
"""Unit tests for the update transaction lifecycle (no torch required)."""
import unittest

from txguard import GateConfig, UpdateTransaction


class DictModel:
    """Minimal model exposing state_dict / load_state_dict."""

    def __init__(self):
        self.state = {"weight": 1.0, "bias": [0.0, 0.0]}

    def state_dict(self):
        return self.state

    def load_state_dict(self, state):
        self.state = {
            "weight": float(state["weight"]),
            "bias": [float(v) for v in state["bias"]],
        }


class TransactionTests(unittest.TestCase):
    def test_begin_takes_deep_snapshot(self):
        model = DictModel()
        tx = UpdateTransaction(model)
        snapshot = tx.begin()
        model.state["weight"] = 9.0
        self.assertEqual(snapshot["weight"], 1.0)

    def test_reject_restores_bit_exact(self):
        model = DictModel()
        tx = UpdateTransaction(model)
        tx.begin()
        model.state["weight"] = 9.0
        model.state["bias"] = [3.0, 4.0]
        self.assertTrue(tx.reject())
        self.assertEqual(model.state, {"weight": 1.0, "bias": [0.0, 0.0]})

    def test_commit_keeps_update(self):
        model = DictModel()
        tx = UpdateTransaction(model)
        tx.begin()
        model.state["weight"] = 2.0
        tx.commit()
        self.assertFalse(tx.in_progress)
        self.assertEqual(model.state["weight"], 2.0)

    def test_cannot_begin_twice(self):
        tx = UpdateTransaction(DictModel())
        tx.begin()
        with self.assertRaises(RuntimeError):
            tx.begin()

    def test_cannot_restore_without_begin(self):
        tx = UpdateTransaction(DictModel())
        with self.assertRaises(RuntimeError):
            tx.restore()

    def test_reject_after_commit_raises(self):
        tx = UpdateTransaction(DictModel())
        tx.begin()
        tx.commit()
        with self.assertRaises(RuntimeError):
            tx.reject()

    def test_evaluate_requires_begin(self):
        tx = UpdateTransaction(DictModel())
        with self.assertRaises(RuntimeError):
            tx.evaluate(selected_accuracy=0.9, k_classes=2)

    def test_evaluate_report_fields(self):
        tx = UpdateTransaction(DictModel(), GateConfig(chance_margin=0.30))
        tx.begin()
        report = tx.evaluate(
            selected_accuracy=0.8,
            k_classes=2,
            baseline_scores={"old": 0.9},
            updated_scores={"old": 0.88},
        )
        self.assertTrue(report.accepted)
        self.assertAlmostEqual(report.threshold, 0.65)
        self.assertEqual(report.k_classes, 2)

    def test_low_accuracy_is_rejected(self):
        tx = UpdateTransaction(DictModel())
        tx.begin()
        report = tx.evaluate(selected_accuracy=0.5, k_classes=2)
        self.assertFalse(report.accepted)

    def test_dropped_capability_is_rejected(self):
        tx = UpdateTransaction(DictModel())
        tx.begin()
        report = tx.evaluate(
            selected_accuracy=0.9,
            k_classes=2,
            baseline_scores={"old": 0.9},
            updated_scores={"old": 0.2},
        )
        self.assertFalse(report.retention)
        self.assertFalse(report.accepted)

    def test_target_validation(self):
        with self.assertRaises(TypeError):
            UpdateTransaction(object())

    def test_state_equal_handles_nested_structures(self):
        from txguard import state_equal

        self.assertTrue(state_equal({"a": [1.0, 2.0]}, {"a": [1.0, 2.0]}))
        self.assertFalse(state_equal({"a": [1.0]}, {"a": [1.0, 2.0]}))
        self.assertFalse(state_equal({"a": 1}, {"b": 1}))


if __name__ == "__main__":
    unittest.main()
