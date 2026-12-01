"""Export predictions or evaluate an existing CNN checkpoint."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, load_config
from src.cnn.predict import export_tests, load_checkpoint, predict
from src.cnn.train import setup_device
from src.data.dataset import make_crops, read_table
from src.data.split import load_splits
from src.evaluation.benchmark import pck, per_part, ground_truth, prediction_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/cnn_final.yaml")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--evaluate", choices=["validation", "test"])
    args = parser.parse_args()
    config = load_config(args.config)
    if args.checkpoint:
        config["checkpoint"] = args.checkpoint.resolve()
    if args.data_dir:
        config["data_dir"] = args.data_dir.resolve()
    device = setup_device(args.device)
    if args.evaluate:
        rows = read_table(config["data_dir"] / "train.csv")
        rows = load_splits(rows, config["split_dir"])[args.evaluate]
        images, scales, offsets = make_crops(rows, config["data_dir"] / "train",
                                             config["model"] != "resnet18_regression")
        model, _ = load_checkpoint(config["checkpoint"], device, config["model"])
        xy = predict(model, config["model"], images, scales, offsets, device,
                     config["batch_size"], config["tta"], config["smooth"])
        result = pck(rows, xy)
        print(f"PCK@0.05 {args.evaluate} = {result:.6f}", flush=True)
        folder = config["output_dir"] / "metrics"
        folder.mkdir(parents=True, exist_ok=True)
        prefix = f"{config['model']}_{args.evaluate}"
        per_part(rows, xy).to_csv(folder / f"{prefix}_parts.csv", index=False)
        prediction_table(rows, xy).to_csv(folder / f"{prefix}_predictions.csv", index=False)
        ground_truth(rows).to_csv(folder / f"{prefix}_ground_truth.csv", index=False)
    else:
        export_tests(config, device)


if __name__ == "__main__":
    main()
