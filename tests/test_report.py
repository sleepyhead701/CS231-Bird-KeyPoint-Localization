"""Checks for the models and metrics used in the course report."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.ablate_resnet import EXPERIMENTS
from src.cnn.models import build_model
from scripts.report_metrics import relative_errors, summarize
from src.config import PROJECT_ROOT, REPORT_CONFIGS, inference_checkpoint, load_config


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.truth = pd.DataFrame({
            "id": ["one_beak", "one_tail", "two_beak", "two_tail"],
            "x": [0, 0, 0, 0], "y": [0, 0, 0, 0],
            "visible": [1, 0, 1, 1], "box_size": [100, 100, 200, 200],
        })
        self.pred = self.truth[["id", "x", "y"]].copy()
        self.pred["x"] = [3, 99, 10, 20]
        self.pred["y"] = [4, 99, 0, 0]

    def test_visible_only_normalization_and_order(self):
        errors = relative_errors(self.truth, self.pred.iloc[::-1])
        self.assertEqual(errors.tolist(), [0.05, 0.05, 0.10])
        for invalid in [self.pred.iloc[:3], pd.concat([self.pred, self.pred.iloc[:1]])]:
            with self.assertRaises(ValueError):
                relative_errors(self.truth, invalid)

    def test_seven_settings_and_paired_changes(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            self.truth.to_csv(path / "test_ground_truth.csv", index=False)
            self.pred.to_csv(path / "test_plain_cnn_regression_none.csv", index=False)
            for name in ["plain_cnn_heatmap", "resnet18_heatmap"]:
                for mode in ["none", "flip", "multiscale"]:
                    pred = self.pred.copy()
                    if mode == "multiscale":
                        pred["x"] = [25, 99, 10, 0]
                    pred.to_csv(path / f"test_{name}_{mode}.csv", index=False)
            result = summarize(path, path, "test")
            self.assertEqual(len(result), 7)
            self.assertTrue((result.correct == 2).all())
            self.assertAlmostEqual(result.nme.iloc[0], 0.2 / 3)
            self.assertEqual(result.gained_vs_single.sum(), 2)
            self.assertEqual(result.lost_vs_single.sum(), 2)

    def test_resnet_ablation(self):
        stages = {stage: (model, aug, pretrained) for stage, model, aug, pretrained in EXPERIMENTS}
        self.assertEqual(stages["crop"], ("resnet18_crop_regression", "none", True))
        self.assertEqual(stages["augment"][:2], stages["scratch"][:2])
        self.assertTrue(stages["augment"][2])
        self.assertFalse(stages["scratch"][2])
        model = build_model(stages["crop"][0], pretrained=False)
        self.assertEqual((model.fc.in_features, model.fc.out_features), (512, 30))

    def test_training_and_inference_paths(self):
        for name in REPORT_CONFIGS:
            cfg = load_config(PROJECT_ROOT / "configs" / name)
            trained = cfg["output_dir"] / "checkpoints" / (cfg["model"] + ".pt")
            self.assertEqual(cfg["checkpoint"], trained)
        with tempfile.TemporaryDirectory() as work, patch("src.config.PROJECT_ROOT", Path(work)):
            trained = Path(work) / "local.pt"
            imported = Path(work) / "outputs/checkpoints/test.pt"
            imported.parent.mkdir(parents=True)
            cfg = {"model": "test", "checkpoint": trained}
            with self.assertRaises(FileNotFoundError):
                inference_checkpoint(cfg)
            imported.touch()
            self.assertEqual(inference_checkpoint(cfg), imported)
            trained.touch()
            self.assertEqual(inference_checkpoint(cfg), trained)
            self.assertEqual(inference_checkpoint(cfg, imported), imported.resolve())
            with self.assertRaises(FileNotFoundError):
                inference_checkpoint(cfg, Path(work) / "missing.pt")
