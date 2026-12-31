"""Evaluate cropped CNN regressors and heatmaps on identical IDs, with one forward pass.

Train with scripts/train_cnn.py --config configs/cnn_plain_regression.yaml and
scripts/train_cnn.py --config configs/cnn_plain.yaml before running this file.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROJECT_ROOT, inference_checkpoint, load_config
from src.cnn.train import setup_device
from src.cnn.predict import load_checkpoint, predict
from src.data.dataset import make_crops, read_table, landmarks
from src.data.split import load_splits
from src.evaluation.benchmark import ground_truth, pck, prediction_table, per_part


def compare(device, data_dir=None, output_dir=None):
    coordinate = load_config(PROJECT_ROOT / "configs/cnn_plain_regression.yaml")
    heatmap = load_config(PROJECT_ROOT / "configs/cnn_plain.yaml")
    data_dir = data_dir or coordinate["data_dir"]
    splits = load_splits(read_table(data_dir / "train.csv"), coordinate["split_dir"])
    split_text = "\n".join(f"{key}:{','.join(table.id)}" for key, table in splits.items())
    digest = hashlib.sha256(split_text.encode()).hexdigest()
    out = output_dir or coordinate["output_dir"] / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    models = {}
    for config in (coordinate, heatmap):
        name = config["model"]
        model, saved = load_checkpoint(inference_checkpoint(config), device, name)
        if saved["split_sha256"] != digest or saved["config"].get("smoke"):
            raise ValueError(f"Wrong split or checkpoint: {name}")
        for key in ("seed", "epochs", "pretrained", "augmentation", "batch_size",
                    "backbone_lr", "head_lr", "pct_start", "div_factor"):
            if saved["config"][key] != coordinate[key]:
                raise ValueError(f"Mismatched {key} for {name}")
        models[name] = model, saved
    summary, pairs, parts = [], [], []
    for split in ("validation", "test"):
        rows = splits[split]
        images, scales, offsets = make_crops(rows, data_dir / "train", True)
        target, visible = landmarks(rows)
        radius = 0.05 * rows[["box_w", "box_h"]].max(axis=1).to_numpy()
        detail = ground_truth(rows)
        detail.to_csv(out / f"{split}_ground_truth.csv", index=False)
        hits = {}
        for name, (model, saved) in models.items():
            args = (model, name, images, scales, offsets, device, coordinate["batch_size"])
            if split == "validation":
                val = float(pck(rows, predict(*args, "flip", False)))
                if abs(val - saved["val"]) > 0.0005:
                    raise RuntimeError(f"Validation score mismatch for {name}")
            xy = predict(*args, "none", False)
            points = prediction_table(rows, xy)
            if not points.id.equals(detail.id):
                raise RuntimeError("Prediction IDs differ from labels")
            score = float(pck(rows, xy))
            delta = xy.astype(float) - target
            dist = np.hypot(delta[..., 0], delta[..., 1])
            hit = (dist <= radius[:, None]) & visible
            if not np.isclose(hit.sum() / visible.sum(), score, rtol=0, atol=1e-9):
                raise RuntimeError("Manual PCK differs from the course scorer")
            hits[name] = hit
            summary.append(dict(split=split, model=name, tta="none", images=len(rows),
                                seed=saved["config"]["seed"], epoch=saved["epoch"],
                                selection_val_flip=saved["val"], params=sum(p.numel() for p in model.parameters()),
                                correct=hit.sum(), visible=visible.sum(), pck=score, split_sha256=digest))
            parts.append(per_part(rows, xy).assign(split=split, model=name))
            for axis in ("x", "y"):
                detail[f"{name}_{axis}"] = points[axis]
            detail[f"{name}_error_px"] = np.where(visible, dist, np.nan).reshape(-1)
            detail[f"{name}_correct"] = hit.reshape(-1)
            points.to_csv(out / f"{split}_{name}_none.csv", index=False)
            print(split, name, int(hit.sum()), "/", int(visible.sum()), f"{score:.5%}", flush=True)
        detail.loc[detail.visible == 1].to_csv(out / f"{split}_paired.csv", index=False)
        a, b = hits["plain_cnn_regression"], hits["plain_cnn_heatmap"]
        pairs.append(dict(split=split, both=(a & b).sum(), only_coordinates=(a & ~b).sum(),
                          only_heatmaps=(~a & b).sum(), neither=(visible & ~a & ~b).sum(),
                          net_gain=b.sum() - a.sum(), delta_pp=100 * (b.sum() - a.sum()) / visible.sum()))
    pd.DataFrame(summary).to_csv(out / "pck.csv", index=False)
    pd.concat(parts, ignore_index=True).to_csv(out / "parts.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "paired_counts.csv", index=False)
    print(pd.DataFrame(pairs).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Override the metrics directory")
    args = parser.parse_args()
    compare(setup_device(args.device), args.data_dir, args.output_dir)
