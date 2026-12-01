"""Load shared ID manifests. Preserve notebook order and reject overlapping splits."""
from pathlib import Path
import numpy as np
import pandas as pd


def split_ids(rows, seed=0):
    count = len(rows) // 10
    if count < 1:
        raise ValueError("At least 10 labeled images are required")
    order = np.random.default_rng(seed).permutation(len(rows))
    return {"train": rows.id.iloc[order[count:-count]].tolist(),
            "validation": rows.id.iloc[order[:count]].tolist(),
            "test": rows.id.iloc[order[-count:]].tolist()}


def load_splits(rows, split_dir):
    indexed = rows.set_index("id", drop=False)
    splits, all_ids = {}, []
    for name in ("train", "validation", "test"):
        manifest = pd.read_csv(Path(split_dir) / f"{name}.csv", dtype={"id": str})
        ids = manifest.id.tolist()
        if not ids or manifest.id.isna().any():
            raise ValueError(f"Empty/invalid {name} manifest")
        all_ids.extend(ids)
        splits[name] = indexed.loc[ids].reset_index(drop=True)
    if len(set(all_ids)) != len(all_ids) or set(all_ids) != set(rows.id):
        raise ValueError("Split manifests overlap or do not cover train.csv exactly")
    return splits
