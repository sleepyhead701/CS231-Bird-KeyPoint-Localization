from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_CONFIGS = ("cnn_plain_regression.yaml", "cnn_plain.yaml", "cnn_resnet18_heatmap.yaml")


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for key in ("data_dir", "split_dir", "output_dir", "checkpoint", "init_checkpoint"):
        if config.get(key):
            value = Path(config[key])
            config[key] = value if value.is_absolute() else PROJECT_ROOT / value
    return config


def inference_checkpoint(config, override=None):
    """Prefer an explicit file, then the training output, then an imported checkpoint."""
    if override is not None:
        candidates = [Path(override).resolve()]
    else:
        candidates = [config["checkpoint"], PROJECT_ROOT / "outputs/checkpoints" / f"{config['model']}.pt"]
    for path in candidates:
        if path.is_file():
            return path
    paths = ", ".join(map(str, dict.fromkeys(candidates)))
    raise FileNotFoundError(f"No checkpoint for {config['model']}. Train the model or supply weights at: {paths}")
