# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 TxGuard contributors
"""Acceptance gates for incremental model updates.

The gates are deliberately small and dependency-free. They turn a
"does this update look good enough?" question into explicit, testable
predicates that can be logged, reviewed, and reused by callers.

The module does not measure accuracy itself: callers are responsible for
computing honest held-out scores and passing them in.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional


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
    """Return whether every baseline score is retained above the threshold.

    A missing key in ``updated`` is treated as a score of 0.0, so dropped
    capabilities fail the gate instead of silently disappearing.
    """
    cfg = config if config is not None else GateConfig()
    for name, before in baseline.items():
        before_f = float(before)
        if not 0.0 <= before_f <= 1.0:
            raise ValueError("baseline score out of [0, 1]: " + repr(name))
        after_f = float(updated.get(name, 0.0))
        if after_f < cfg.retention_ratio * before_f:
            return False
    return True


@dataclass(frozen=True)
class GateReport:
    """Immutable record of one acceptance evaluation."""

    learnability: bool
    retention: bool
    rollback: bool
    selected_accuracy: float
    k_classes: int
    threshold: float

    @property
    def accepted(self) -> bool:
        """An update is accepted only when all three checks pass."""
        return self.learnability and self.retention and self.rollback
