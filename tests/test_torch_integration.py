# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""Optional PyTorch integration tests (skipped when torch is absent)."""
import copy
import unittest
import warnings

from txguard import UpdateTransaction, state_equal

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

    def test_optimizer_state_is_restored(self):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        inputs = torch.randn(8, 2)
        for _ in range(3):
            loss = model(inputs).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        before = copy.deepcopy(optimizer.state_dict())
        tx = UpdateTransaction(model, optimizer=optimizer)
        tx.begin()
        for _ in range(2):
            loss = model(inputs).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertFalse(state_equal(optimizer.state_dict(), before))
        self.assertTrue(tx.reject())
        self.assertTrue(state_equal(optimizer.state_dict(), before))

    def test_nan_weights_rollback_verifies(self):
        model = nn.Linear(2, 2)
        with torch.no_grad():
            model.weight[0, 0] = float("nan")
        tx = UpdateTransaction(model)
        tx.begin()
        with torch.no_grad():
            model.weight.fill_(1.0)
        self.assertTrue(tx.reject())
        self.assertTrue(bool(torch.isnan(model.weight[0, 0])))

    def test_signed_zero_tensors_are_bit_exact(self):
        left = torch.tensor([0.0])
        right = torch.tensor([-0.0])
        self.assertFalse(state_equal({"w": left}, {"w": right}))
        self.assertTrue(state_equal({"w": left}, {"w": left.clone()}))

    def test_context_manager_restores_after_exception(self):
        model = nn.Linear(2, 2)
        with torch.no_grad():
            original = model.weight.detach().clone()
        with self.assertRaises(RuntimeError):
            with UpdateTransaction(model):
                with torch.no_grad():
                    model.weight.zero_()
                raise RuntimeError("training crashed")
        self.assertTrue(torch.equal(model.weight, original))

    def test_transformer_rollback_is_bit_exact(self):
        # Deterministic check: eval() disables dropout inside TransformerEncoder.
        model = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=16, nhead=2, batch_first=True, dropout=0.0),
            num_layers=2,
        ).eval()
        x = torch.randn(2, 6, 16)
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

    def test_warns_when_trainable_module_has_no_optimizer(self):
        model = nn.Linear(2, 2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tx = UpdateTransaction(model)
            tx.begin()
            tx.commit()
        messages = [str(item.message) for item in caught]
        self.assertTrue(any("optimizer" in message for message in messages), messages)

    def test_no_warning_when_optimizer_is_passed(self):
        model = nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tx = UpdateTransaction(model, optimizer=optimizer)
            tx.begin()
            tx.commit()
        messages = [str(item.message) for item in caught]
        self.assertEqual(messages, [])

    def test_sparse_nan_state_is_bit_exact(self):
        indices = torch.tensor([[0, 1]])
        sparse = torch.sparse_coo_tensor(indices, torch.tensor([float("nan"), 1.0]), (2,))
        same = torch.sparse_coo_tensor(indices, torch.tensor([float("nan"), 1.0]), (2,))
        different = torch.sparse_coo_tensor(indices, torch.tensor([2.0, 1.0]), (2,))
        self.assertTrue(state_equal({"t": sparse}, {"t": same}))
        self.assertFalse(state_equal({"t": sparse}, {"t": different}))

    def test_quantized_tensors_compare_bit_exact(self):
        quantized = torch.quantize_per_tensor(torch.randn(8), 0.1, 10, torch.quint8)
        self.assertTrue(state_equal({"q": quantized}, {"q": quantized.clone()}))

    def test_adapter_module_transaction(self):
        # Adapter-only usage: wrapping only the adapter keeps snapshots small.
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
