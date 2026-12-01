"""Visibility-aware coordinate regression with hand-crafted features."""
import time
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

MODEL_NAMES = ("Ridge", "RBF–Nyström", "k-NN", "Extra Trees")

def fit_regressors(x, target, visible, estimator_factory):
    return [
        estimator_factory().fit(x[mask], target[mask, part])
        for part, mask in enumerate(visible.T)
    ]


def predict_regressors(estimators, x):
    return np.stack([estimator.predict(x) for estimator in estimators], axis=1)


class VisibleKNN:
    def __init__(self, x, target, visible, jobs=8):
        self.index = NearestNeighbors(n_neighbors=min(96, len(x)), algorithm="brute", n_jobs=jobs).fit(x)
        self.target = target
        self.visible = visible
        self.fallback = (target * visible[..., None]).sum(axis=0) / visible.sum(axis=0)[:, None]

    def predict(self, x):
        batches = []
        for start in range(0, len(x), 256):
            distance, indices = self.index.kneighbors(x[start:start + 256])
            visible = self.visible[indices]
            selected = visible & (visible.cumsum(axis=1) <= 15)
            weights = selected / (distance[..., None] ** 2 + 1e-6)
            total = weights.sum(axis=1)
            weighted = (self.target[indices] * weights[..., None]).sum(axis=1)
            estimate = np.divide(weighted, total[..., None], out=np.zeros_like(weighted),
                                 where=total[..., None] > 0)
            batches.append(np.where(total[..., None] > 0, estimate, self.fallback))
        return np.concatenate(batches)


def fit_models(x, target, visible, seed=0, jobs=8):
    if not visible.any(axis=0).all():
        raise ValueError("Every landmark needs visible training samples")
    models = {}
    for name in MODEL_NAMES:
        start = time.perf_counter()
        if name == "Ridge":
            models[name] = fit_regressors(x, target, visible, lambda: Ridge(alpha=0.5))
        elif name == "RBF–Nyström":
            rng = np.random.default_rng(seed)
            pairs = rng.integers(len(x), size=(2048, 2))
            sq_distance = ((x[pairs[:, 0]] - x[pairs[:, 1]]) ** 2).sum(axis=1)
            gamma = 1.0 / max(np.median(sq_distance), 1e-8)
            kernel = Nystroem(gamma=gamma, n_components=min(768, len(x)), random_state=seed, n_jobs=jobs)
            transformed = kernel.fit_transform(x).astype(np.float32, copy=False)
            models[name] = kernel, fit_regressors(transformed, target, visible, lambda: Ridge(alpha=0.2))
        elif name == "k-NN":
            models[name] = VisibleKNN(x, target, visible, jobs)
        else:
            models[name] = fit_regressors(
                x, target, visible,
                lambda: ExtraTreesRegressor(n_estimators=40, max_features=0.25, min_samples_leaf=8,
                                            max_depth=24, n_jobs=jobs, random_state=seed),
            )
        print(f"{name} | fit {time.perf_counter() - start:.1f}s", flush=True)
    return models


def predict_model(model, name, x):
    if name == "k-NN":
        return model.predict(x)
    if name == "RBF–Nyström":
        kernel, regressors = model
        return predict_regressors(regressors, kernel.transform(x).astype(np.float32, copy=False))
    return predict_regressors(model, x)
