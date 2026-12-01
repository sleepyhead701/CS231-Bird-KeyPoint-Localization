"""CSV, RGB crops and named bird landmarks shared by the pipelines."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

PARTS = (
    "back", "beak", "belly", "breast", "crown", "forehead", "left_eye",
    "left_leg", "left_wing", "nape", "right_eye", "right_leg", "right_wing", "tail", "throat",
)
FLIP_PARTS = tuple(PARTS.index(p.replace("left_", "right_") if p.startswith("left_")
                              else p.replace("right_", "left_")) for p in PARTS)
SIZE = 160
STRIDE = 4
SIDE = SIZE // STRIDE


def read_table(path, labeled=True):
    rows = pd.read_csv(path, dtype={"id": str})
    required = ["id", "width", "height", "box_x", "box_y", "box_w", "box_h"]
    if labeled:
        required += [f"{p}_{field}" for p in PARTS for field in ("x", "y", "visible")]
    missing = set(required) - set(rows.columns)
    if missing or rows.empty or rows.id.isna().any() or rows.id.duplicated().any():
        raise ValueError(f"Invalid CSV {path}, missing columns {sorted(missing)}")
    box = rows[["width", "height", "box_x", "box_y", "box_w", "box_h"]].to_numpy()
    if not np.isfinite(box).all() or (rows[["width", "height", "box_w", "box_h"]] <= 0).any().any():
        raise ValueError(f"Invalid dimensions in {path}")
    if labeled:
        found = tuple(c.removesuffix("_visible") for c in rows if c.endswith("_visible"))
        if found != PARTS:
            raise ValueError("Landmark order differs from the checkpoint schema")
        xy, visible = landmarks(rows)
        if not np.isfinite(xy[visible]).all():
            raise ValueError("Visible landmarks must have finite coordinates")
        for part in PARTS:
            if not rows[f"{part}_visible"].isin([0, 1]).all():
                raise ValueError(f"Invalid visibility for {part}")
            if rows.loc[rows[f"{part}_visible"] == 1, [f"{part}_x", f"{part}_y"]].isna().any().any():
                raise ValueError(f"Missing visible coordinates for {part}")
    return rows


def landmarks(rows):
    xy = np.stack([rows[[f"{p}_x", f"{p}_y"]].fillna(0).to_numpy() for p in PARTS], axis=1)
    visible = rows[[f"{p}_visible" for p in PARTS]].to_numpy() == 1
    return xy.astype(np.float32), visible


def read_image(folder, row):
    path = Path(folder) / f"{row.id}.jpg"
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imread(str(path), flags)
    if image is None or image.shape[:2] != (row.height, row.width):
        raise ValueError(f"Missing image or CSV/image size mismatch {path}")
    return image


def crop_geometry(row, size=SIZE, use_box=True):
    if use_box:
        scale = size / (1.30 * max(row.box_w, row.box_h))
        center = np.array([row.box_x + row.box_w / 2, row.box_y + row.box_h / 2])
        offset = (size - 1) / 2 - scale * center
    else:
        scale = size / max(row.width, row.height)
        offset = np.zeros(2)
    return np.float32(scale), np.asarray(offset, dtype=np.float32)


def make_crops(rows, folder, use_box=True, size=SIZE):
    images = np.empty((len(rows), size, size, 3), dtype=np.uint8)
    scales = np.empty(len(rows), dtype=np.float32)
    offsets = np.empty((len(rows), 2), dtype=np.float32)
    for i, row in enumerate(rows.itertuples(index=False)):
        image = read_image(folder, row)
        scale, offset = crop_geometry(row, size, use_box)
        matrix = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]], dtype=np.float32)
        crop = cv2.warpAffine(image, matrix, (size, size), borderValue=(128, 128, 128))
        images[i] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        scales[i], offsets[i] = scale, offset
    return images, scales, offsets


def resolve_test(data_dir, split):
    if split not in ("public_test", "private_test"):
        raise ValueError(f"Unsupported test split {split}")
    data_dir = Path(data_dir)
    candidates = (data_dir / f"{split}.csv", data_dir / split / f"{split}.csv")
    csv_path = next((p for p in candidates if p.is_file()), None)
    if csv_path is None:
        raise FileNotFoundError(f"No {split}.csv in {data_dir}")
    rows = read_table(csv_path, labeled=False)
    folder = data_dir / split
    if not (folder / f"{rows.id.iloc[0]}.jpg").is_file():
        folder = folder / split
    return rows, folder


class BirdDataset(Dataset):
    """In-memory crops, with coordinates in crop pixels and a boolean mask."""

    def __init__(self, rows, folder, use_box=True):
        self.rows = rows.reset_index(drop=True)
        self.images, self.scales, self.offsets = make_crops(rows, folder, use_box)
        xy, self.visible = landmarks(rows)
        self.xy = xy * self.scales[:, None, None] + self.offsets[:, None, :]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return {"id": self.rows.id.iloc[index], "image": self.images[index],
                "xy": self.xy[index], "visible": self.visible[index],
                "scale": self.scales[index], "offset": self.offsets[index]}
