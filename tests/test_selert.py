"""Offline checks for the model equations, data layout and training protocol."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader

import train
from data import Windows
from models.SeleRT import Model, StatAwareDynamicLayerFusion


class EquationTests(unittest.TestCase):
    def test_layer_fusion(self):
        fusion = StatAwareDynamicLayerFusion(7, d_llm=8).eval()
        states = [torch.randn(2, 5, 8) for _ in range(7)]
        z, weights = fusion(states, torch.randn(2, 10))
        torch.testing.assert_close(weights.sum(1), torch.ones(2))
        raw = sum(h * weights[:, j, None, None] for j, h in enumerate(states))
        torch.testing.assert_close(z, fusion.fusion_norm(raw))
        self.assertFalse(torch.allclose(z, raw))

    def test_pair_mask_and_consistency(self):
        args = train.parse_args(["ETTh2-96"])
        args.llm_init, args.enc_in, args.llm_dim, args.e_layers = "no_llm", 2, 768, 1
        model = Model(args).eval()
        ids = torch.arange(24) // 2
        mask = model.patch_alignment._create_patch_self_mask()
        self.assertTrue(torch.equal(mask == 0, ids[:, None] == ids[None, :]))
        saved = {}

        def capture(module, inputs, output):
            saved["q"] = output[0]

        def save_patch(module, inputs, output):
            saved["ts"] = output

        model.patch_alignment.register_forward_hook(capture)
        model.tsproj.register_forward_hook(save_patch)
        y, loss = model(torch.randn(2, 96, 2), None, None, None)
        self.assertEqual(tuple(y.shape), (2, 96, 2))
        q, ts = saved["q"], saved["ts"]
        eq21 = (q - ts).square().sum(-1).mean()
        torch.testing.assert_close(loss * 768, eq21 * args.reg_weight)
        # Holding the query fixed isolates the direct target path.
        dq = torch.autograd.grad(loss, q, retain_graph=True)[0]
        via_query = torch.autograd.grad(q, ts, dq, retain_graph=True)[0]
        torch.testing.assert_close(torch.autograd.grad(loss, ts)[0], via_query)

    def test_window_order(self):
        values = torch.arange(20).reshape(10, 2)
        data = Windows(values, torch.zeros(10, 6), 4, 2)
        self.assertEqual(len(data), 10)
        x, _, y = data[5]
        torch.testing.assert_close(x, values[:4, 1:])
        torch.testing.assert_close(y, values[4:6, 1:])

    def test_presets(self):
        for name in train.PRESETS:
            args = train.parse_args([name])
            self.assertIn(args.data, train.FILES)
            self.assertEqual(args.data_path, args.data)
            self.assertGreater(args.epochs, 0)

    def test_validation_and_checkpoint(self):
        class Toy(nn.Module):
            def __init__(self, args):
                super().__init__()
                self.bias = nn.Parameter(torch.tensor(0.0))

            def forward(self, x, marks, a, b, mode="train"):
                out = x + self.bias
                return (out, out.new_zeros(())) if mode == "train" else out

        ds = Windows(torch.arange(10.).view(-1, 1), torch.zeros(10, 6), 2, 2)
        metrics = train.evaluate(Toy(None), DataLoader(ds, batch_size=3), "cpu")
        self.assertEqual(metrics, {"mse": 4., "mae": 2.})
        with tempfile.TemporaryDirectory() as out:
            args = train.parse_args(["ETTh2-96", "--epochs", "2", "--batch-size", "2",
                                     "--output", out])
            with patch.object(train, "splits", return_value=(ds, ds, ds)), \
                 patch.object(train, "Model", Toy), \
                 patch.object(train, "evaluate", side_effect=[
                     {"mse": 1.}, {"mse": 2.}, {"mse": 9.}]) as ev:
                train.train(args)
            self.assertEqual(ev.call_count, 3)
            result = json.loads(next(Path(out).glob("*/result.json")).read_text())
            self.assertEqual(result["epoch"], 1)
            self.assertEqual(result["test"]["mse"], 9.)


if __name__ == "__main__":
    unittest.main()
