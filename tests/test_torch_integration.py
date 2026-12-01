# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 TxGuard contributors
"""Optional PyTorch integration test (skipped when torch is absent)."""
import unittest

from txguard import UpdateTransaction

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TorchIntegrationTests(unittest.TestCase):
    def test_rollback_is_bit_exact(self):
        model = nn.Linear(4, 2)
        before_bias = model.bias.detach().clone()
        before_weight = model.weight.detach().clone()
        tx = UpdateTransaction(model)
        tx.begin()
        with torch.no_grad():
            model.weight.add_(1.0)
            model.bias.fill_(3.0)
        self.assertTrue(tx.reject())
        self.assertTrue(torch.equal(model.bias, before_bias))
        self.assertTrue(torch.equal(model.weight, before_weight))

    def test_commit_keeps_parameters(self):
        model = nn.Linear(2, 2)
        tx = UpdateTransaction(model)
        tx.begin()
        with torch.no_grad():
            model.bias.fill_(1.0)
        tx.commit()
        self.assertTrue(torch.equal(model.bias, torch.ones(2)))


if __name__ == "__main__":
    unittest.main()
