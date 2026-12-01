"""Train a CNN using the checked-in shared split manifests."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, load_config
from src.cnn.train import fit, setup_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/cnn_baseline.yaml")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true", help="One epoch on 128 train / 32 validation images")
    parser.add_argument("--force", action="store_true", help="Replace the training output checkpoint")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_dir:
        config["data_dir"] = args.data_dir.resolve()
    if args.init_checkpoint:
        config["init_checkpoint"] = args.init_checkpoint.resolve()
    fit(config, setup_device(args.device), args.smoke, args.force)


if __name__ == "__main__":
    main()
