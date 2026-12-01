"""PCK uses the supplied scorer, measured in original-image pixels."""
import numpy as np
import pandas as pd
from src.data.dataset import PARTS, landmarks
from .scorer import score


def prediction_table(rows, xy):
    xy = np.asarray(xy)
    if xy.shape != (len(rows), len(PARTS), 2) or not np.isfinite(xy).all():
        raise ValueError("Prediction shape or coordinates are invalid")
    return pd.DataFrame({
        "id": [f"{image_id}_{part}" for image_id in rows.id for part in PARTS],
        "x": xy[..., 0].reshape(-1), "y": xy[..., 1].reshape(-1),
    })


def ground_truth(rows):
    xy, visible = landmarks(rows)
    frame = prediction_table(rows, xy)
    frame["visible"] = visible.reshape(-1).astype(int)
    frame["box_size"] = np.repeat(rows[["box_w", "box_h"]].max(axis=1).to_numpy(), len(PARTS))
    return frame


def pck(rows, xy):
    return score(ground_truth(rows), prediction_table(rows, xy), "id")


def per_part(rows, xy):
    truth, visible = landmarks(rows)
    radius = 0.05 * rows[["box_w", "box_h"]].max(axis=1).to_numpy()
    correct = (np.linalg.norm(xy - truth, axis=-1) <= radius[:, None]) & visible
    counts = visible.sum(axis=0)
    values = np.divide(correct.sum(axis=0), counts, out=np.full(len(PARTS), np.nan), where=counts > 0)
    return pd.DataFrame({"part": PARTS, "visible": counts, "pck": values})
