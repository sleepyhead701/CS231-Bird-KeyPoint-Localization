"""Check the matched CNN encoders and coordinate flip convention."""
import unittest

import numpy as np
import torch
from src.cnn.models import build_model
from src.cnn.predict import predict
from src.data.dataset import FLIP_PARTS, PARTS, SIZE


class CoordinateTests(unittest.TestCase):
    def test_same_initial_features(self):
        torch.manual_seed(0)
        direct = build_model("plain_cnn_regression")
        torch.manual_seed(0)
        spatial = build_model("plain_cnn_heatmap")
        for name, param in direct.encoder.state_dict().items():
            self.assertTrue(torch.equal(param, spatial.encoder.state_dict()[name]))
        self.assertEqual(sum(p.numel() for p in direct.parameters()), 1180926)
        self.assertEqual(direct.eval()(torch.zeros(1, 3, SIZE, SIZE)).shape, (1, 30))

    def test_flip_and_restore(self):
        xy = torch.arange(2 * len(PARTS)).float().reshape(1, -1, 2) + 42
        mirrored = xy[:, FLIP_PARTS].clone()
        mirrored[..., 0] = SIZE - 1 - mirrored[..., 0]

        class Stub(torch.nn.Module):
            def forward(self, x):
                return (next(predictions) / SIZE - 0.5).flatten(1)

        for mode in ("none", "flip"):
            predictions = iter([xy, mirrored])
            images = np.zeros((1, SIZE, SIZE, 3), dtype=np.uint8)
            offsets = np.array([[2, -4]])
            result = predict(Stub(), "plain_cnn_regression", images, np.array([2.0]),
                             offsets, torch.device("cpu"), tta=mode)
            np.testing.assert_allclose(result, (xy.numpy() - offsets[:, None, :]) / 2, atol=1e-5)
