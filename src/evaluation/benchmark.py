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


def per_part(rows, xy, *, baseline=None):
    truth, visible = landmarks(rows)
    radius = 0.05 * rows[["box_w", "box_h"]].max(axis=1).to_numpy()
    # Match scorer precision at the inclusive 5% boundary.
    delta = np.asarray(xy, dtype=float) - truth
    distance = np.hypot(delta[..., 0], delta[..., 1])
    correct = (distance <= radius[:, None]) & visible
    counts = visible.sum(axis=0)
    values = np.divide(correct.sum(axis=0), counts, out=np.full(len(PARTS), np.nan), where=counts > 0)
    table = pd.DataFrame({"part": PARTS, "visible": counts, "pck": values})
    # Keep the existing CNN schema by default. Hidden points never contribute to errors.
    if baseline is not None:
        # Compare paired predictions on exactly the same visible labels.
        base_delta = np.asarray(baseline, dtype=float) - truth
        base_correct = (np.hypot(base_delta[..., 0], base_delta[..., 1]) <= radius[:, None]) & visible
        table["correct"] = correct.sum(axis=0)
        table["missed"] = counts - table.correct
        table["gained_vs_single"] = (correct & ~base_correct).sum(axis=0)
        table["lost_vs_single"] = (base_correct & ~correct).sum(axis=0)
        size = rows[["box_w", "box_h"]].max(axis=1).to_numpy()
        table["median_error_ratio"] = [
            np.median(distance[mask, i] / size[mask]) if mask.any() else np.nan
            for i, mask in enumerate(visible.T)
        ]
    return table
