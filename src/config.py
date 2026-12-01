from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for key in ("data_dir", "split_dir", "output_dir", "checkpoint", "init_checkpoint"):
        if config.get(key):
            value = Path(config[key])
            config[key] = value if value.is_absolute() else PROJECT_ROOT / value
    return config
