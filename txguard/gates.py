# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""Acceptance gates for incremental model updates.

The gates are deliberately small and dependency-free. They turn a
"does this update look good enough?" question into explicit, testable
predicates that can be logged, reviewed, and reused by callers.

The module does not measure accuracy itself: callers are responsible for
computing honest held-out scores and passing them in.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class GateConfig:
    """Thresholds used by the acceptance gates.

    Attributes:
        chance_margin: Additive margin above chance level, in [0, 1].
        retention_ratio: Minimum fraction of each baseline score that must
            be retained, in [0, 1].
    """

    chance_margin: float = 0.30
    retention_ratio: float = 0.90

    def __post_init__(self) -> None:
        if not 0.0 <= self.chance_margin <= 1.0:
            raise ValueError("chance_margin must be in [0, 1]")
        if not 0.0 <= self.retention_ratio <= 1.0:
            raise ValueError("retention_ratio must be in [0, 1]")


def chance_level(k_classes: int) -> float:
    """Return the uniform chance level for ``k_classes`` classes."""
    if k_classes < 2:
        raise ValueError("k_classes must be >= 2")
    return 1.0 / float(k_classes)


def learnability_threshold(
    k_classes: int, config: Optional[GateConfig] = None
) -> float:
    """Return the minimum accuracy required for an update to be admitted."""
    cfg = config if config is not None else GateConfig()
    chance = chance_level(k_classes)
    return chance + cfg.chance_margin * (1.0 - chance)


def learnability_ok(
    accuracy: float, k_classes: int, config: Optional[GateConfig] = None
) -> bool:
    """Return whether ``accuracy`` clears the learnability gate."""
    return float(accuracy) >= learnability_threshold(k_classes, config)


def retention_ok(
    baseline: Mapping[str, float],
    updated: Mapping[str, float],
    config: Optional[GateConfig] = None,
) -> bool:
    """Return whether every baseline capability is retained above threshold.

    Missing keys fail the gate regardless of the baseline score: a capability
    that is not measured after the update is not evidence of retention.
    """
    cfg = config if config is not None else GateConfig()
    for name, before in baseline.items():
        before_f = float(before)
        if not 0.0 <= before_f <= 1.0:
            raise ValueError("baseline score out of [0, 1]: " + repr(name))
        if name not in updated:
            return False
        after_f = float(updated[name])
        if after_f < cfg.retention_ratio * before_f:
            return False
    return True


@dataclass(frozen=True)
class GateReport:
    """Immutable record of one acceptance evaluation.

    ``rollback`` is tri-state:

    * ``None`` - rollback has not been verified yet (the default);
    * ``True`` - the caller verified a bit-exact restore;
    * ``False`` - a restore was attempted and did not verify exactly.

    ``rollback`` never defaults to ``True``: verification is only recorded
    when supplied. A failed rollback vetoes ``accepted``; an unchecked
    rollback is not claimed as verified.
    """

    learnability: bool
    retention: bool
    rollback: Optional[bool] = None
    selected_accuracy: float = 0.0
    k_classes: int = 2
    threshold: float = 0.0

    @property
    def rollback_checked(self) -> bool:
        """Whether a rollback verification result has been supplied."""
        return self.rollback is not None

    @property
    def precheck_passed(self) -> bool:
        """Whether both accuracy checks pass (rollback excluded)."""
        return self.learnability and self.retention

    @property
    def rollback_verified(self) -> bool:
        """Whether a bit-exact rollback was explicitly verified."""
        return self.rollback is True

    @property
    def accepted(self) -> bool:
        """Whether the update passes acceptance.

        This is the learnability/retention decision. A failed rollback
        verification vetoes acceptance; an unchecked rollback is simply not
        claimed as verified (use ``rollback_verified`` for that).
        """
        return self.precheck_passed and self.rollback is not False

    def with_rollback(self, verified: bool) -> "GateReport":
        """Return a copy with the rollback verification result attached."""
        return replace(self, rollback=bool(verified))

    def to_dict(self) -> dict:
        """Return a JSON-friendly dictionary, including derived fields."""
        return {
            "learnability": self.learnability,
            "retention": self.retention,
            "rollback": self.rollback,
            "rollback_checked": self.rollback_checked,
            "rollback_verified": self.rollback_verified,
            "precheck_passed": self.precheck_passed,
            "accepted": self.accepted,
            "selected_accuracy": self.selected_accuracy,
            "k_classes": self.k_classes,
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GateReport":
        """Rebuild a report from :meth:`to_dict` output (derived keys ignored)."""
        rollback = data.get("rollback")
        return cls(
            learnability=bool(data["learnability"]),
            retention=bool(data["retention"]),
            rollback=None if rollback is None else bool(rollback),
            selected_accuracy=float(data.get("selected_accuracy", 0.0)),
            k_classes=int(data.get("k_classes", 2)),
            threshold=float(data.get("threshold", 0.0)),
        )
