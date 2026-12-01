# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 TxGuard contributors
"""TxGuard: transactional, gated updates for PyTorch models.

The package exposes two small layers:

* :mod:`txguard.gates` - dependency-free acceptance predicates.
* :mod:`txguard.tx` - snapshot / validate / commit-or-rollback lifecycle.

See README.md for a quickstart and docs/design.md for the rationale.
"""
from .gates import (
    GateConfig,
    GateReport,
    chance_level,
    learnability_ok,
    learnability_threshold,
    retention_ok,
)
from .tx import UpdateTransaction, state_equal

__version__ = "0.1.0"

__all__ = [
    "GateConfig",
    "GateReport",
    "UpdateTransaction",
    "chance_level",
    "learnability_ok",
    "learnability_threshold",
    "retention_ok",
    "state_equal",
    "__version__",
]
