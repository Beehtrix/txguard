# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""Checks that examples/numpy_adapter.py accepts a good update and rejects a bad one."""
import importlib.util
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "numpy_adapter.py"


def load_example():
    spec = importlib.util.spec_from_file_location("numpy_adapter_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(np is None, "NumPy is not installed")
class NumpyAdapterExampleTests(unittest.TestCase):
    def test_accept_then_reject(self):
        example = load_example()
        adapter = example.NumpyAdapter(example.NumpyModel())

        self.assertTrue(example.attempt(adapter, 0.91))
        self.assertTrue(np.array_equal(adapter.model.weights, np.ones(3)))

        self.assertFalse(example.attempt(adapter, 0.52))
        self.assertTrue(np.array_equal(adapter.model.weights, np.ones(3)))


if __name__ == "__main__":
    unittest.main()
