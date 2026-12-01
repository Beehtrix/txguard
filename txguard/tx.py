# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""Transactional wrapper around models with ``state_dict`` support.

Typical flow::

    with UpdateTransaction(model, optimizer=optimizer) as tx:
        apply_candidate_update(model, optimizer)
        report = tx.evaluate(
            selected_accuracy=0.93,
            k_classes=2,
            baseline_scores={"old": 0.90},
            updated_scores={"old": 0.89},
        )
        if report.precheck_passed:
            tx.commit()
    # Leaving the block without commit rolls back automatically.

For explicit control::

    tx = UpdateTransaction(model)
    tx.begin()
    ...
    rollback_ok = tx.reject()          # restores and verifies
    final = report.with_rollback(rollback_ok)

Scope: the transaction snapshots the model ``state_dict`` (parameters and
buffers) plus, when provided, ``optimizer.state_dict()`` and
``scheduler.state_dict()``. It does not snapshot RNG state, dataloaders, or
any other training state. Use the context-manager form to get automatic
rollback on exceptions.
"""
from __future__ import annotations

import copy
import struct
import warnings
from typing import Any, Mapping, Optional

from .gates import GateConfig, GateReport, learnability_ok, learnability_threshold, retention_ok


def _is_tensor(value: Any) -> bool:
    return hasattr(value, "detach") and hasattr(value, "shape") and hasattr(value, "dtype")


def _is_numpy(value: Any) -> bool:
    return type(value).__module__.split(".")[0] == "numpy"


def _float_bits_equal(left: float, right: float) -> bool:
    return struct.pack(">d", float(left)) == struct.pack(">d", float(right))


def _numpy_equal(left: Any, right: Any) -> bool:
    try:
        import numpy as np
    except ImportError:
        return False
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        if not (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)):
            return False
        if left.shape != right.shape or left.dtype != right.dtype:
            return False
        return np.ascontiguousarray(left).tobytes() == np.ascontiguousarray(right).tobytes()
    if left.dtype != right.dtype:
        return False
    return left.tobytes() == right.tobytes()


def _dense_tensor(value: Any) -> Any:
    """Return a dense, dequantised CPU tensor when possible."""
    out = value.detach()
    try:
        out = out.cpu()
    except Exception:
        pass
    try:
        if getattr(out, "is_sparse", False) or getattr(out, "is_sparse_csr", False):
            out = out.to_dense()
    except Exception:
        pass
    try:
        if getattr(out, "is_quantized", False):
            out = out.dequantize()
    except Exception:
        pass
    return out


def _tensor_equal(left: Any, right: Any, torch_module: Any) -> bool:
    """Bit-exact tensor comparison with a NaN-consistent fallback.

    Byte views are preferred. Sparse and quantised tensors are densified /
    dequantised first; if a byte view is still impossible, a value comparison
    is used that treats NaN positions as equal, so the fallback does not
    contradict the primary NaN semantics.
    """
    try:
        left_bytes = _dense_tensor(left).contiguous().view(torch_module.uint8)
        right_bytes = _dense_tensor(right).contiguous().view(torch_module.uint8)
        return bool(torch_module.equal(left_bytes, right_bytes))
    except Exception:
        pass
    try:
        left_dense = _dense_tensor(left)
        right_dense = _dense_tensor(right)
        if tuple(left_dense.shape) != tuple(right_dense.shape):
            return False
        if left_dense.is_floating_point() or right_dense.is_floating_point():
            if not torch_module.equal(torch_module.isnan(left_dense), torch_module.isnan(right_dense)):
                return False
            return bool(torch_module.equal(torch_module.nan_to_num(left_dense), torch_module.nan_to_num(right_dense)))
        return bool(torch_module.equal(left_dense, right_dense))
    except Exception:
        return False


def state_equal(left: Any, right: Any) -> bool:
    """Bit-exact structural equality for model/optimizer state.

    Handles mappings, lists/tuples, PyTorch tensors, NumPy arrays/scalars, and
    plain Python values. Floats are compared by IEEE-754 bit pattern, so
    ``0.0`` and ``-0.0`` differ while two NaN values with identical bits are
    equal. Torch tensors are compared byte-for-byte on CPU.
    """
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return False
        return all(state_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if type(left) is not type(right) or len(left) != len(right):
            return False
        return all(state_equal(a, b) for a, b in zip(left, right))
    if _is_tensor(left) or _is_tensor(right):
        if not (_is_tensor(left) and _is_tensor(right)):
            return False
        try:
            import torch
        except ImportError:
            return False
        if tuple(left.shape) != tuple(right.shape):
            return False
        if left.dtype != right.dtype:
            return False
        if left.device != right.device:
            return False
        return _tensor_equal(left, right, torch)
    if _is_numpy(left) or _is_numpy(right):
        if not (_is_numpy(left) and _is_numpy(right)):
            return False
        return _numpy_equal(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, float):
        return _float_bits_equal(left, right)
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


class UpdateTransaction:
    """Snapshot / validate / commit-or-rollback around one model update.

    The transaction is single-process and non-reentrant. It records no hidden
    history beyond the active snapshot; callers keep their own audit logs.
    """

    def __init__(
        self,
        target: Any,
        config: Optional[GateConfig] = None,
        *,
        optimizer: Optional[Any] = None,
        scheduler: Optional[Any] = None,
    ):
        if not hasattr(target, "state_dict") or not hasattr(target, "load_state_dict"):
            raise TypeError("target must provide state_dict() and load_state_dict()")
        for name, obj in (("optimizer", optimizer), ("scheduler", scheduler)):
            if obj is not None and not (
                hasattr(obj, "state_dict") and hasattr(obj, "load_state_dict")
            ):
                raise TypeError(name + " must provide state_dict() and load_state_dict()")
        self._target = target
        self._optimizer = optimizer
        self._scheduler = scheduler
        self._config = config if config is not None else GateConfig()
        self._model_snapshot: Optional[dict] = None
        self._optimizer_snapshot: Optional[dict] = None
        self._scheduler_snapshot: Optional[dict] = None
        self._last_report: Optional[GateReport] = None
        self._last_rollback_verified: Optional[bool] = None
        self._warned_missing_optimizer = False

    @property
    def config(self) -> GateConfig:
        """The gate configuration used by this transaction."""
        return self._config

    @property
    def in_progress(self) -> bool:
        """Whether a snapshot is currently held."""
        return self._model_snapshot is not None

    @property
    def snapshot_scope(self) -> list:
        """Names of the state objects covered by the current snapshot."""
        scope = ["model"]
        if self._optimizer is not None:
            scope.append("optimizer")
        if self._scheduler is not None:
            scope.append("scheduler")
        return scope

    @property
    def last_report(self) -> Optional[GateReport]:
        """The most recent report produced by :meth:`evaluate`."""
        return self._last_report

    @property
    def last_rollback_verified(self) -> Optional[bool]:
        """The result of the most recent restore verification, if any."""
        return self._last_rollback_verified

    def begin(self) -> dict:
        """Take deep snapshots and start the transaction."""
        if self._model_snapshot is not None:
            raise RuntimeError("a transaction is already in progress")
        if (
            self._optimizer is None
            and not self._warned_missing_optimizer
            and hasattr(self._target, "parameters")
            and hasattr(self._target, "named_parameters")
        ):
            warnings.warn(
                "target looks like a trainable module but no optimizer was passed; "
                "only the model state_dict is covered by this transaction. "
                "Pass optimizer=... to include optimizer state.",
                UserWarning,
                stacklevel=2,
            )
            self._warned_missing_optimizer = True
        self._model_snapshot = copy.deepcopy(dict(self._target.state_dict()))
        if self._optimizer is not None:
            self._optimizer_snapshot = copy.deepcopy(self._optimizer.state_dict())
        if self._scheduler is not None:
            self._scheduler_snapshot = copy.deepcopy(self._scheduler.state_dict())
        self._last_report = None
        self._last_rollback_verified = None
        return self._model_snapshot

    def _restore_all(self) -> bool:
        verified = True
        self._target.load_state_dict(self._model_snapshot)
        verified = verified and state_equal(self._target.state_dict(), self._model_snapshot)
        if self._optimizer is not None:
            self._optimizer.load_state_dict(self._optimizer_snapshot)
            verified = verified and state_equal(
                self._optimizer.state_dict(), self._optimizer_snapshot
            )
        if self._scheduler is not None:
            self._scheduler.load_state_dict(self._scheduler_snapshot)
            verified = verified and state_equal(
                self._scheduler.state_dict(), self._scheduler_snapshot
            )
        return bool(verified)

    def restore(self) -> bool:
        """Restore every in-scope object and report bit-exact verification."""
        if self._model_snapshot is None:
            raise RuntimeError("no transaction in progress")
        verified = self._restore_all()
        self._last_rollback_verified = verified
        return verified

    def _clear(self) -> None:
        self._model_snapshot = None
        self._optimizer_snapshot = None
        self._scheduler_snapshot = None

    def commit(self) -> None:
        """Drop the snapshot and keep the current state."""
        if self._model_snapshot is None:
            raise RuntimeError("no transaction in progress")
        self._clear()

    def reject(self) -> bool:
        """Restore, verify bit-exactness, and end the transaction."""
        if self._model_snapshot is None:
            raise RuntimeError("no transaction in progress")
        verified = self._restore_all()
        self._last_rollback_verified = verified
        self._clear()
        return verified

    def abort(self) -> bool:
        """Reject an open transaction; return False if none is open."""
        if self._model_snapshot is None:
            return False
        return self.reject()

    def evaluate(
        self,
        *,
        selected_accuracy: float,
        k_classes: int,
        baseline_scores: Optional[Mapping[str, float]] = None,
        updated_scores: Optional[Mapping[str, float]] = None,
        rollback_ok: Optional[bool] = None,
    ) -> GateReport:
        """Evaluate all gates and return an immutable report.

        ``rollback_ok`` defaults to ``None`` (unchecked). ``accepted`` is the
        learnability/retention decision; a failed rollback vetoes it, while an
        unchecked rollback is not claimed as verified (use
        :attr:`GateReport.rollback_verified`, or attach a result with
        :meth:`GateReport.with_rollback`).

        Args:
            selected_accuracy: Held-out accuracy of the candidate update.
            k_classes: Number of classes or task labels for chance level.
            baseline_scores: Accuracy per existing capability before update.
            updated_scores: Accuracy per existing capability after update.
            rollback_ok: Optional rollback verification result (e.g. from
                :meth:`reject` or :meth:`restore`). Pass explicitly when known.
        """
        if self._model_snapshot is None:
            raise RuntimeError("call begin() before evaluate()")
        report = GateReport(
            learnability=learnability_ok(selected_accuracy, k_classes, self._config),
            retention=retention_ok(
                baseline_scores or {}, updated_scores or {}, self._config
            ),
            rollback=None if rollback_ok is None else bool(rollback_ok),
            selected_accuracy=float(selected_accuracy),
            k_classes=int(k_classes),
            threshold=learnability_threshold(k_classes, self._config),
        )
        self._last_report = report
        return report

    def __enter__(self) -> "UpdateTransaction":
        self.begin()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        # Fail-safe: any transaction still open when the block exits is rolled
        # back, whether the exit was normal (forgot commit) or exceptional.
        if self.in_progress:
            try:
                self.reject()
            except Exception:
                if exc_type is None:
                    raise
        return False
