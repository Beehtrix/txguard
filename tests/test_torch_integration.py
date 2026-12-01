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

    def test_transformer_rollback_is_bit_exact(self):
        # Deterministic check: eval() disables dropout inside TransformerEncoder.
        model = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=16, nhead=2, batch_first=True, dropout=0.0),
            num_layers=2,
        ).eval()
        x = torch.randint(0, 20, (2, 6))
        tx = UpdateTransaction(model)
        tx.begin()
        with torch.no_grad():
            before = model(x).detach().clone()
            for parameter in model.parameters():
                parameter.add_(0.01)
        self.assertTrue(tx.reject())
        with torch.no_grad():
            after = model(x).detach()
        self.assertTrue(torch.equal(after, before))

    def test_adapter_module_transaction(self):
        # PEFT-style usage: wrapping only the adapter keeps snapshots small.
        class Adapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.down = nn.Linear(16, 4, bias=False)
                self.up = nn.Linear(4, 16, bias=False)

            def forward(self, x):
                return self.up(self.down(x))

        adapter = Adapter().eval()
        snapshot_params = sum(p.numel() for p in adapter.parameters())
        self.assertLess(snapshot_params, 1000)
        tx = UpdateTransaction(adapter)
        tx.begin()
        with torch.no_grad():
            adapter.up.weight.add_(1.0)
        self.assertTrue(tx.reject())


if __name__ == "__main__":
    unittest.main()
