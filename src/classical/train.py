"""Run the four classical models with train-only PCA and validation selection."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.data.dataset import PARTS, read_table
from src.data.split import load_splits
from src.evaluation.benchmark import pck, per_part
from .features import features_for, to_original, TTA_VIEWS
from .models import fit_models, predict_model


def compare_views(rows, features, matrices, fitted, *, selection=None):
    records = []
    breakdown = {}
    for augmentation, (pca, models) in fitted.items():
        x = pca.transform(features.reshape(-1, features.shape[-1]))
        for name, model in models.items():
            local = predict_model(model, name, x).reshape(len(rows), len(TTA_VIEWS), len(PARTS), 2)
            original = to_original(local, matrices)
            for tta, xy in ((False, original[:, 0]), (True, original.mean(axis=1))):
                # Save both paired views for the selected model without fitting it again.
                if selection is not None and (name, augmentation) == (
                    selection["model"], selection["augmentation"]
                ):
                    breakdown[tta] = per_part(rows, xy, baseline=original[:, 0])
                records.append({"model": name, "augmentation": augmentation, "tta": tta, "pck": pck(rows, xy)})
    return pd.DataFrame(records), breakdown


def run_benchmark(config, smoke=False):
    cv2.setNumThreads(1)
    rows = read_table(config["data_dir"] / "train.csv")
    splits = load_splits(rows, config["split_dir"])
    if smoke:
        splits = {name: frame.iloc[:128 if name == "train" else 24] for name, frame in splits.items()}
    folder = config["data_dir"] / "train"
    fitted = {}
    features, targets, visibility = features_for(splits["train"], folder, True, config["seed"], config["jobs"])
    output = Path(config["output_dir"]) / ("smoke" if smoke else "metrics")
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4), config_context(working_memory=256):
        for augmentation in (False, True):
            if augmentation:
                x = features.reshape(-1, features.shape[-1])
                y = targets.reshape(-1, len(PARTS), 2)
                visible = visibility.reshape(-1, len(PARTS))
            else:
                x, y, visible = features[:, 0], targets[:, 0], visibility[:, 0]
            print(f"Augmentation {augmentation} | {len(x)} samples", flush=True)
            dimensions = min(config["pca_components"], len(x) - 1, x.shape[1])
            pca = PCA(n_components=dimensions, svd_solver="randomized", iterated_power=3,
                      random_state=config["seed"])
            reduced = np.ascontiguousarray(pca.fit_transform(x))
            fitted[augmentation] = pca, fit_models(reduced, y, visible, config["seed"], config["jobs"])
        del features, targets, visibility, x, y, visible, reduced
        features, matrices = features_for(splits["validation"], folder, False, config["seed"], config["jobs"])
        validation, _ = compare_views(splits["validation"], features, matrices, fitted)
        selected = validation.sort_values("pck", ascending=False, kind="stable").iloc[0]
        selection = {"model": selected.model, "augmentation": bool(selected.augmentation),
                     "tta": bool(selected.tta), "validation": float(selected.pck),
                     "smoke": smoke, "seed": config["seed"]}
        (output / "classical_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        print(f"Selected on validation {selection}", flush=True)
        features, matrices = features_for(splits["test"], folder, False, config["seed"], config["jobs"])
        test, breakdown = compare_views(splits["test"], features, matrices, fitted, selection=selection)

    # Reconcile visible-point counts with the official scorer before publishing the breakdown.
    winner = test.loc[(test.model == selection["model"]) &
                      (test.augmentation == selection["augmentation"])]
    for tta in (False, True):
        parts = breakdown[tta]
        score = parts.correct.sum() / max(1, parts.visible.sum())
        if score != winner.loc[winner.tta == tta, "pck"].item():
            raise ValueError("Part counts disagree with the test score")

    # Keep the selected configuration distinct from the paired TTA experiment.
    breakdown[selection["tta"]].to_csv(output / "classical_test_parts.csv", index=False)
    breakdown[True].to_csv(output / "classical_tta_parts.csv", index=False)
    results = validation.merge(test, on=["model", "augmentation", "tta"], suffixes=("_validation", "_test"))
    results.to_csv(output / "classical_benchmark.csv", index=False)
    print(results.to_string(index=False), flush=True)
    return results
