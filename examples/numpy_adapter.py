# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""Wrap a NumPy-only model in a state_dict adapter: one accept, one reject.

Run with ``python examples/numpy_adapter.py`` (needs NumPy, not PyTorch).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from txguard import UpdateTransaction  # noqa: E402


class NumpyModel:
    """A linear model whose parameters are plain NumPy arrays."""

    def __init__(self):
        self.weights = np.zeros(3)
        self.bias = np.zeros(1)


class NumpyAdapter:
    """Expose the state_dict()/load_state_dict() pair that txguard expects."""

    def __init__(self, model):
        self.model = model

    def state_dict(self):
        return {"weights": self.model.weights, "bias": self.model.bias}

    def load_state_dict(self, state):
        self.model.weights = state["weights"].copy()
        self.model.bias = state["bias"].copy()


def attempt(adapter, accuracy):
    """Apply an update, gate it on `accuracy` (illustrative), commit or roll back."""
    with UpdateTransaction(adapter) as tx:
        adapter.model.weights += 1.0
        report = tx.evaluate(selected_accuracy=accuracy, k_classes=2)
        if report.accepted:
            tx.commit()
        else:
            print("rollback bit-exact:", tx.reject())
    return report.accepted


if __name__ == "__main__":
    adapter = NumpyAdapter(NumpyModel())
    print("good update accepted:", attempt(adapter, 0.91), adapter.model.weights)
    print("bad update accepted:", attempt(adapter, 0.52), adapter.model.weights)
