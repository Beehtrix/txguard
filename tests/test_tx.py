# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""Unit tests for the update transaction lifecycle (no torch required)."""
import unittest

from txguard import GateConfig, UpdateTransaction, state_equal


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


class DictOptimizer:
    """Minimal optimizer exposing state_dict / load_state_dict."""

    def __init__(self):
        self.state = {"step": 0, "exp_avg": [0.0, 0.0]}

    def state_dict(self):
        return self.state

    def load_state_dict(self, state):
        self.state = {"step": int(state["step"]), "exp_avg": [float(v) for v in state["exp_avg"]]}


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

    def test_evaluate_does_not_claim_rollback_verification(self):
        tx = UpdateTransaction(DictModel(), GateConfig(chance_margin=0.30))
        tx.begin()
        report = tx.evaluate(
            selected_accuracy=0.8,
            k_classes=2,
            baseline_scores={"old": 0.9},
            updated_scores={"old": 0.88},
        )
        self.assertIsNone(report.rollback)
        self.assertFalse(report.rollback_checked)
        self.assertFalse(report.rollback_verified)
        self.assertTrue(report.accepted)
        self.assertTrue(report.precheck_passed)
        self.assertAlmostEqual(report.threshold, 0.65)
        self.assertEqual(report.k_classes, 2)

    def test_reject_result_can_be_attached_to_report(self):
        model = DictModel()
        tx = UpdateTransaction(model)
        tx.begin()
        report = tx.evaluate(selected_accuracy=0.5, k_classes=2)
        verified = tx.reject()
        final = report.with_rollback(verified)
        self.assertTrue(final.rollback_verified)
        self.assertFalse(final.accepted)  # learnability failed

    def test_failed_rollback_vetoes_acceptance(self):
        tx = UpdateTransaction(DictModel())
        tx.begin()
        report = tx.evaluate(selected_accuracy=0.9, k_classes=2, rollback_ok=False)
        self.assertFalse(report.accepted)

    def test_explicit_rollback_result_is_used(self):
        tx = UpdateTransaction(DictModel())
        tx.begin()
        report = tx.evaluate(selected_accuracy=0.8, k_classes=2, rollback_ok=True)
        self.assertTrue(report.accepted)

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

    def test_optimizer_validation(self):
        with self.assertRaises(TypeError):
            UpdateTransaction(DictModel(), optimizer=object())

    def test_snapshot_scope_with_optimizer(self):
        tx = UpdateTransaction(DictModel(), optimizer=DictOptimizer())
        self.assertEqual(tx.snapshot_scope, ["model", "optimizer"])
        tx.begin()
        self.assertTrue(tx.in_progress)
        tx.commit()

    def test_optimizer_state_is_rolled_back(self):
        model = DictModel()
        optimizer = DictOptimizer()
        tx = UpdateTransaction(model, optimizer=optimizer)
        tx.begin()
        optimizer.state = {"step": 7, "exp_avg": [1.0, 2.0]}
        self.assertTrue(tx.reject())
        self.assertEqual(optimizer.state, {"step": 0, "exp_avg": [0.0, 0.0]})

    def test_last_rollback_verified_is_recorded(self):
        tx = UpdateTransaction(DictModel())
        tx.begin()
        self.assertIsNone(tx.last_rollback_verified)
        self.assertTrue(tx.reject())
        self.assertTrue(tx.last_rollback_verified)

    def test_abort_without_transaction_returns_false(self):
        tx = UpdateTransaction(DictModel())
        self.assertFalse(tx.abort())

    def test_context_manager_rolls_back_on_exception(self):
        model = DictModel()
        with self.assertRaises(ValueError):
            with UpdateTransaction(model) as tx:
                model.state["weight"] = 9.0
                raise ValueError("boom")
        self.assertEqual(model.state["weight"], 1.0)
        self.assertFalse(tx.in_progress)

    def test_context_manager_rolls_back_without_commit(self):
        model = DictModel()
        with UpdateTransaction(model):
            model.state["weight"] = 9.0
        self.assertEqual(model.state["weight"], 1.0)

    def test_context_manager_keeps_after_commit(self):
        model = DictModel()
        with UpdateTransaction(model) as tx:
            model.state["weight"] = 9.0
            tx.commit()
        self.assertEqual(model.state["weight"], 9.0)

    def test_state_equal_handles_nested_structures(self):
        self.assertTrue(state_equal({"a": [1.0, 2.0]}, {"a": [1.0, 2.0]}))
        self.assertFalse(state_equal({"a": [1.0]}, {"a": [1.0, 2.0]}))
        self.assertFalse(state_equal({"a": 1}, {"b": 1}))

    def test_state_equal_is_bit_exact_for_floats(self):
        self.assertFalse(state_equal({"w": 0.0}, {"w": -0.0}))
        self.assertTrue(state_equal({"w": float("nan")}, {"w": float("nan")}))


if __name__ == "__main__":
    unittest.main()
