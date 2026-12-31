"""Controlled ResNet-18 replay. The historical CUB seed list is not assumed here."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROJECT_ROOT, load_config
from src.cnn.predict import load_checkpoint, predict
from src.cnn.train import fit, setup_device
from src.data.dataset import make_crops, read_table
from src.data.split import load_splits
from src.evaluation.benchmark import pck


# (experiment, architecture, training augmentation, initialize from ImageNet)
EXPERIMENTS = (
    ("full", "resnet18_regression", "none", True),
    ("crop", "resnet18_crop_regression", "none", True),
    ("heatmap", "resnet18_heatmap", "none", True),
    ("augment", "resnet18_heatmap", "standard", True),
    ("scratch", "resnet18_heatmap", "standard", False),
)


def run(data_dir, out, seeds, device, smoke):
    base = load_config(PROJECT_ROOT / "configs/cnn_baseline.yaml")
    base.update(data_dir=data_dir, epochs=15, validation_tta="none")
    splits = load_splits(read_table(data_dir / "train.csv"), base["split_dir"])
    # Smoke runs intentionally skip downloading pretrained weights and never use test.
    evaluation = splits["validation"].iloc[:32] if smoke else splits["test"]
    root = out / ("smoke" if smoke else "full")
    if (root / "runs.csv").exists():
        raise FileExistsError(f"Existing experiment at {root}. Choose a different --output-dir.")
    results = []
    for seed in seeds:
        for stage, name, augmentation, pretrained in EXPERIMENTS:
            if smoke and stage == "scratch":
                continue  # In smoke mode every model is already randomly initialized.
            folder = root / f"seed_{seed}" / stage
            config = dict(base, model=name, seed=seed, augmentation=augmentation,
                          output_dir=folder, pretrained=pretrained and not smoke,
                          checkpoint=folder / ("smoke" if smoke else "checkpoints") / f"{name}.pt")
            checkpoint = fit(config, device, smoke=smoke)
            model, saved = load_checkpoint(checkpoint, device, name)
            images, scales, offsets = make_crops(evaluation, data_dir / "train", use_box=stage != "full")
            # Augment and TTA share exactly the same weights.
            modes = ("none", "multiscale") if stage == "augment" else ("none",)
            for mode in modes:
                xy = predict(model, name, images, scales, offsets, device, config["batch_size"], mode, False)
                results.append(dict(seed=seed, stage="tta" if mode == "multiscale" else stage,
                                    split="validation_smoke" if smoke else "test", epoch=saved["epoch"],
                                    validation=saved["val"], pck=pck(evaluation, xy)))
            del model, saved, images
            pd.DataFrame(results).to_csv(root / "runs.csv", index=False)
    summary = pd.DataFrame(results).groupby("stage", sort=False).pck.agg(["count", "mean", "std"])
    summary.to_csv(root / "summary.csv")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with train.csv and train/")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/resnet_ablation")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="Training seeds, keeping split IDs fixed")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct, non-negative training seeds")
    run(args.data_dir.resolve(), args.output_dir.resolve(), args.seeds, setup_device(args.device), args.smoke)
