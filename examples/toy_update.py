# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""A dependency-free example: accept a good update, reject a bad one.

Run with::

    python examples/toy_update.py

The "model" is a dictionary so the example runs without PyTorch. Real usage
would pass a ``torch.nn.Module`` (or any object with state_dict support).
"""
import sys
from pathlib import Path

# Allow running this example directly from a clone without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from txguard import GateConfig, UpdateTransaction  # noqa: E402


class DictModel:
    """Tiny stand-in for a model."""

    def __init__(self):
        self.state = {"weight": [0.0, 0.0], "bias": 0.0}

    def state_dict(self):
        return self.state

    def load_state_dict(self, state):
        self.state = {
            "weight": [float(v) for v in state["weight"]],
            "bias": float(state["bias"]),
        }


def apply_update(model):
    model.state["weight"][0] = 1.0
    model.state["bias"] = 0.5


def run(accepted: bool) -> None:
    model = DictModel()
    # The context manager rolls back automatically on exceptions or when a
    # still-open transaction leaves the block without commit().
    with UpdateTransaction(model, GateConfig()) as tx:
        apply_update(model)

        # Scores below are illustrative; a real caller computes them on held-out
        # data and passes them in.
        report = tx.evaluate(
            selected_accuracy=0.91 if accepted else 0.52,
            k_classes=2,
            baseline_scores={"old-task": 0.90},
            updated_scores={"old-task": 0.89 if accepted else 0.40},
        )
        print("report:", report)

        if report.accepted:
            tx.commit()
            print("committed")
        else:
            print("rolled back, bit-exact:", tx.reject())
    print("final state:", model.state)


if __name__ == "__main__":
    print("== good update ==")
    run(accepted=True)
    print("== bad update ==")
    run(accepted=False)
