# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""Optional NumPy integration tests (skipped when numpy is absent)."""
import unittest

from txguard import UpdateTransaction, state_equal

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy is not installed")
class NumpyIntegrationTests(unittest.TestCase):
    def test_arrays_compare_bit_exact(self):
        self.assertTrue(
            state_equal({"w": np.array([1.0, 2.0])}, {"w": np.array([1.0, 2.0])})
        )
        self.assertFalse(
            state_equal({"w": np.array([1.0])}, {"w": np.array([1.0, 2.0])})
        )

    def test_nan_arrays_compare_bit_exact(self):
        self.assertTrue(
            state_equal({"w": np.array([np.nan])}, {"w": np.array([np.nan])})
        )

    def test_array_model_rollback_verifies(self):
        class ArrayModel:
            def __init__(self):
                self.state = {"w": np.array([1.0, 2.0])}

            def state_dict(self):
                return self.state

            def load_state_dict(self, state):
                self.state = {"w": state["w"].copy()}

        model = ArrayModel()
        tx = UpdateTransaction(model)
        tx.begin()
        model.state["w"][0] = 9.0
        self.assertTrue(tx.reject())
        self.assertTrue(np.array_equal(model.state["w"], np.array([1.0, 2.0])))


if __name__ == "__main__":
    unittest.main()
