"""Display visible target landmarks and optional original-pixel predictions."""
import matplotlib.pyplot as plt
import numpy as np
from src.data.dataset import PARTS


def plot_landmarks(image_rgb, xy, visible, prediction=None, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(image_rgb)
    xy = np.asarray(xy)
    visible = np.asarray(visible, dtype=bool)
    ax.scatter(xy[visible, 0], xy[visible, 1], c="lime", marker="o", label="Ground truth")
    if prediction is not None:
        prediction = np.asarray(prediction)
        ax.scatter(prediction[visible, 0], prediction[visible, 1], c="red", marker="x", label="Prediction")
    for name, point, show in zip(PARTS, xy, visible):
        if show:
            ax.annotate(name, point, fontsize=7)
    ax.legend()
    ax.set_axis_off()
    return ax
