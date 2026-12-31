"""Measure the seven CNN settings from the two comparisons, without retraining."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROJECT_ROOT
from src.evaluation.scorer import score


def relative_errors(truth, predictions):
    """Return errors indexed by visible landmark ID, in units of the longer box edge."""
    if truth.empty or truth.id.isna().any() or truth.id.duplicated().any():
        raise ValueError("Invalid ground truth IDs")
    if predictions.id.duplicated().any() or set(predictions.id) != set(truth.id):
        raise ValueError("Prediction IDs must match the complete set of landmark IDs")
    if not truth.visible.isin([0, 1]).all() or not truth.visible.any():
        raise ValueError("Invalid visibility mask or no visible landmarks")
    ref = truth.loc[truth.visible == 1].set_index("id")
    pred = predictions.set_index("id").loc[ref.index]
    if (ref.box_size <= 0).any() or not np.isfinite(ref.box_size).all():
        raise ValueError("Invalid box size")
    errors = np.hypot(pred.x - ref.x, pred.y - ref.y) / ref.box_size
    if not np.isfinite(errors).all():
        raise ValueError("Invalid coordinates")
    return errors


def summarize(heads, heatmaps, split):
    truth = pd.read_csv(heatmaps / f"{split}_ground_truth.csv")
    settings = [(heads, "plain_cnn_regression", "none")]
    settings.extend((heatmaps, name, mode)
                    for name in ("plain_cnn_heatmap", "resnet18_heatmap")
                    for mode in ("none", "flip", "multiscale"))
    rows = []
    baseline = {}
    for folder, name, mode in settings:
        pred = pd.read_csv(folder / f"{split}_{name}_{mode}.csv")
        err = relative_errors(truth, pred)
        hit = err <= 0.05
        official = score(truth, pred, "id")
        if not np.isclose(hit.mean(), official, rtol=0, atol=1e-12):
            raise ValueError(f"PCK differs from scorer for {name}/{mode}")
        if mode == "none":
            baseline[name] = hit
        original = baseline[name]
        rows.append(dict(split=split, model=name, tta=mode, visible=len(hit),
                         correct=hit.sum(), pck_025=(err <= 0.025).mean(),
                         pck_05=official, pck_10=(err <= 0.10).mean(),
                         nme=err.mean(), median_error=err.median(),
                         gained_vs_single=(hit & ~original).sum(),
                         lost_vs_single=(~hit & original).sum()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--heads", type=Path, default=PROJECT_ROOT / "outputs/cnn_heads/metrics")
    parser.add_argument("--heatmaps", type=Path, default=PROJECT_ROOT / "outputs/cnn_plain/metrics")
    args = parser.parse_args()
    result = summarize(args.heads, args.heatmaps, args.split)
    result.to_csv(args.heatmaps / f"{args.split}_report.csv", index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
