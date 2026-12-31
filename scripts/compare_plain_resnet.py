"""Compare two heatmap checkpoints on identical held-out IDs, with and without TTA."""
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
from src.data.dataset import PARTS, make_crops, read_table, landmarks
from src.data.split import load_splits, split_ids
from src.evaluation.benchmark import pck, ground_truth, prediction_table


def compare(config, resnet, device, output_dir=None):
    if config["model"] != "plain_cnn_heatmap":
        raise ValueError("The CNN comparison requires the plain_cnn_heatmap model")
    resnet_config = load_config(PROJECT_ROOT / "configs/cnn_resnet18_heatmap.yaml")
    rows = read_table(config["data_dir"] / "train.csv")
    splits = load_splits(rows, config["split_dir"])
    # The older ResNet checkpoint stores a seed, but predates split hashes.
    split_text = "\n".join(f"{name}:{','.join(part.id)}" for name, part in splits.items())
    split_hash = hashlib.sha256(split_text.encode()).hexdigest()
    out = output_dir or config["output_dir"] / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = {"plain_cnn_heatmap": inference_checkpoint(config),
                   "resnet18_heatmap": inference_checkpoint(resnet_config, resnet)}
    summary, part_rows, paired = [], [], []
    for split in ["validation", "test"]:
        data = splits[split]
        truth, visible = landmarks(data)
        radius = 0.05 * data[["box_w", "box_h"]].max(axis=1).to_numpy()
        images, scales, offsets = make_crops(data, config["data_dir"] / "train", True)
        details = ground_truth(data)
        details.to_csv(out / f"{split}_ground_truth.csv", index=False)
        for name, path in checkpoints.items():
            model, saved = load_checkpoint(path, device, name)
            seed = saved["config"]["seed"]
            expected = split_ids(rows, seed)
            if any(splits[k].id.tolist() != v for k, v in expected.items()):
                raise ValueError("Unexpected split order or IDs")
            if saved.get("split_sha256", split_hash) != split_hash or saved["config"].get("smoke"):
                raise ValueError("Unexpected training setup")
            nparams = sum(p.numel() for p in model.parameters())
            nenc = sum(p.numel() for p in model.encoder.parameters())
            for tta in ["none", "flip", "multiscale"]:
                xy = predict(model, name, images, scales, offsets, device, config["batch_size"], tta, False)
                points = prediction_table(data, xy)
                score = float(pck(data, xy))
                delta = xy.astype(float) - truth
                distance = np.hypot(delta[..., 0], delta[..., 1])
                correct = (distance <= radius[:, None]) & visible
                if not np.isclose(correct.sum() / visible.sum(), score, atol=1e-9, rtol=0):
                    raise RuntimeError("Recomputed PCK differs from scorer")
                if split == "validation" and tta == "flip" and abs(saved["val"] - score) > 0.0005:
                    raise RuntimeError(f"Validation differs from checkpoint: {score} vs {saved['val']}")
                summary.append(dict(split=split, model=name, tta=tta, epoch=saved["epoch"],
                                    encoder_params=nenc, params=nparams, correct=correct.sum(),
                                    visible=visible.sum(), pck=score, split_sha256=split_hash))
                print(split, name, tta, int(correct.sum()), int(visible.sum()), f"{score:.5%}", flush=True)
                for idx, part in enumerate(PARTS):
                    part_rows.append(dict(split=split, model=name, tta=tta, part=part,
                                          correct=correct[:, idx].sum(), visible=visible[:, idx].sum(),
                                          pck=correct[:, idx].sum() / visible[:, idx].sum()))
                points.to_csv(out / f"{split}_{name}_{tta}.csv", index=False)
                if tta == "multiscale":
                    for axis in ["x", "y"]:
                        details[f"{name}_{axis}"] = points[axis]
                    details[f"{name}_error_px"] = np.where(visible, distance, np.nan).reshape(-1)
                    details[f"{name}_correct"] = correct.reshape(-1)
            del model, saved
        details = details.loc[details.visible == 1].copy()
        details.to_csv(out / f"{split}_paired.csv", index=False)
        a, b = [details[f"{name}_correct"] for name in checkpoints]
        paired.append(dict(split=split, both=(a & b).sum(), only_plain=(a & ~b).sum(),
                           only_resnet=(~a & b).sum(), neither=(~a & ~b).sum()))
    for fname, values in [("pck", summary), ("parts", part_rows), ("paired_counts", paired)]:
        pd.DataFrame(values).to_csv(out / f"{fname}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/cnn_plain.yaml")
    parser.add_argument("--resnet", type=Path, help="Override the ResNet-18 training checkpoint")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Override the metrics directory")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_dir:
        config["data_dir"] = args.data_dir.resolve()
    compare(config, args.resnet, setup_device(args.device), args.output_dir)
