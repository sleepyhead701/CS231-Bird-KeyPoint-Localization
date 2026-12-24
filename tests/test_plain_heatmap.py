"""Check the plain CNN geometry used in the slide deck and the comparison."""
import unittest

import torch
from torch import nn
from src.cnn.models import build_model
from src.cnn.train import heatmap_loss


class PlainHeatmapTests(unittest.TestCase):
    def test_from_scratch(self):
        with self.assertRaises(ValueError):
            build_model("plain_cnn_heatmap", pretrained=True)

    def test_pyramid_and_gradients(self):
        model = build_model("plain_cnn_heatmap").eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1242415)
        self.assertEqual(sum(isinstance(m, nn.Conv2d) for m in model.encoder.modules()), 8)
        shapes = []
        hooks = [layer.register_forward_hook(lambda _, args, y: shapes.append(tuple(y.shape[1:])))
                 for layer in model.encoder]
        logits = model(torch.randn(1, 3, 160, 160))
        for hook in hooks:
            hook.remove()
        self.assertEqual(shapes, [(32, 40, 40), (64, 20, 20), (128, 10, 10), (256, 5, 5)])
        self.assertEqual(tuple(logits.shape), (1, 15, 40, 40))
        loss = heatmap_loss(logits, torch.full((1, 15, 2), 80.0), torch.ones(1, 15, dtype=torch.bool))
        loss.backward()
        for block in model.encoder:
            grad = block[0].weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().max() > 0)
