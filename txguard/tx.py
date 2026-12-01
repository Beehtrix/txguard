# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 TxGuard contributors
"""Transactional wrapper around models with ``state_dict`` support.

Typical flow::

    tx = UpdateTransaction(model)
    tx.begin()
    apply_candidate_update(model)
    report = tx.evaluate(
        selected_accuracy=0.93,
        k_classes=2,
        baseline_scores={"old": 0.90},
        updated_scores={"old": 0.89},
    )
    if report.accepted:
        tx.commit()
    else:
        rollback_ok = tx.reject()

``reject`` restores the exact snapshot and verifies bit-exact equality,
so a caller can surface the verification result to its own logs.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Optional

from .gates import GateConfig, GateReport, learnability_ok, learnability_threshold, retention_ok


def state_equal(left: Any, right: Any) -> bool:
    """Best-effort structural equality for state dictionaries.

    Supports mappings, sequences, and tensor-like objects. Tensor comparison
    uses ``torch.equal`` when PyTorch is importable; otherwise tensor-like
    values are treated as unequal rather than silently passing.
    """
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return False
        return all(state_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(state_equal(a, b) for a, b in zip(left, right))
    if hasattr(left, "detach") and hasattr(left, "shape") and hasattr(left, "dtype"):
        try:
            import torch
        except ImportError:
            return False
        return bool(torch.equal(left, right))
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


class UpdateTransaction:
    """Snapshot / validate / commit-or-rollback around one model update.

    The transaction is intentionally single-process and non-reentrant. It
    records no hidden history beyond the active snapshot; callers keep their
    own audit logs.
    """

    def __init__(self, target: Any, config: Optional[GateConfig] = None):
        if not hasattr(target, "state_dict") or not hasattr(target, "load_state_dict"):
            raise TypeError("target must provide state_dict() and load_state_dict()")
        self._target = target
        self._config = config if config is not None else GateConfig()
        self._snapshot: Optional[dict] = None

    @property
    def config(self) -> GateConfig:
        """The gate configuration used by this transaction."""
        return self._config

    @property
    def in_progress(self) -> bool:
        """Whether a snapshot is currently held."""
        return self._snapshot is not None

    def begin(self) -> dict:
        """Take a deep snapshot and start the transaction."""
        if self._snapshot is not None:
            raise RuntimeError("a transaction is already in progress")
        self._snapshot = copy.deepcopy(dict(self._target.state_dict()))
        return self._snapshot

    def restore(self) -> bool:
        """Load the snapshot and return whether the state is bit-exact."""
        if self._snapshot is None:
            raise RuntimeError("no transaction in progress")
        self._target.load_state_dict(self._snapshot)
        return state_equal(self._target.state_dict(), self._snapshot)

    def commit(self) -> None:
        """Drop the snapshot and keep the current state."""
        if self._snapshot is None:
            raise RuntimeError("no transaction in progress")
        self._snapshot = None

    def reject(self) -> bool:
        """Restore the snapshot, end the transaction, and report bit-exactness."""
        if self._snapshot is None:
            raise RuntimeError("no transaction in progress")
        ok = self.restore()
        self._snapshot = None
        return ok

    def evaluate(
        self,
        *,
        selected_accuracy: float,
        k_classes: int,
        baseline_scores: Optional[Mapping[str, float]] = None,
        updated_scores: Optional[Mapping[str, float]] = None,
        rollback_ok: bool = True,
    ) -> GateReport:
        """Evaluate all gates and return an immutable report.

        Args:
            selected_accuracy: Held-out accuracy of the candidate update.
            k_classes: Number of classes or task labels for chance level.
            baseline_scores: Accuracy per existing capability before update.
            updated_scores: Accuracy per existing capability after update.
            rollback_ok: Caller-supplied rollback verification result. If a
                caller already called ``reject()`` it can pass that result.
        """
        if self._snapshot is None:
            raise RuntimeError("call begin() before evaluate()")
        return GateReport(
            learnability=learnability_ok(selected_accuracy, k_classes, self._config),
            retention=retention_ok(
                baseline_scores or {}, updated_scores or {}, self._config
            ),
            rollback=bool(rollback_ok),
            selected_accuracy=float(selected_accuracy),
            k_classes=int(k_classes),
            threshold=learnability_threshold(k_classes, self._config),
        )
