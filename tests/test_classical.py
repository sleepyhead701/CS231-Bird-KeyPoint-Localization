"""Kiểm tra bảng lỗi và luồng benchmark bằng ảnh giả lập."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd

from src.classical.train import run_benchmark
from src.data.dataset import PARTS
from src.evaluation.benchmark import per_part, pck


class ClassicalTests(unittest.TestCase):
    def test_part_counts_and_threshold(self):
        # Hai bbox khác nhau cùng có điểm nằm đúng ngưỡng, điểm khuất phải bị bỏ qua.
        data = dict(id=["a", "b"], box_w=[100, 50], box_h=[50, 200])
        for part in PARTS:
            data.update({part + "_x": 0, part + "_y": 0, part + "_visible": 0})
        data.update(back_visible=[1, 1], beak_visible=[1, 0])
        rows = pd.DataFrame(data)
        xy = np.zeros((2, len(PARTS), 2))
        xy[:, 0] = [[3, 4], [0, 10]]
        xy[:, 1, 0] = [6, 100]
        baseline = np.zeros_like(xy)
        baseline[0, 0, 0] = 10
        parts = per_part(rows, xy, baseline=baseline)
        self.assertEqual(parts.gained_vs_single.tolist(), [1, 0] + [0] * 13)
        self.assertEqual(parts.lost_vs_single.tolist(), [0, 1] + [0] * 13)
        self.assertEqual(parts.correct.sum(), 2)
        self.assertEqual(parts.missed.sum(), 1)
        self.assertEqual(parts.visible.sum(), 3)
        self.assertEqual(parts.median_error_ratio.iloc[1], 0.06)
        self.assertTrue(np.isnan(parts.pck.iloc[2]))
        self.assertTrue(np.isnan(parts.median_error_ratio.iloc[2]))
        self.assertEqual(pck(rows, xy), 2 / 3)
        self.assertEqual(list(per_part(rows, xy)), ["part", "visible", "pck"])

    def test_benchmark_exports_validation_winner(self):
        # Thư mục tạm cách ly dữ liệu giả lập với các kết quả thực nghiệm.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train").mkdir()
            rng = np.random.default_rng(0)
            rows = []
            for i in range(16):
                row = dict(id=f"bird{i}", width=100, height=100, box_x=0, box_y=0, box_w=100, box_h=100)
                for part in PARTS:
                    row[part + "_x"], row[part + "_y"] = rng.integers(40, 61, 2)
                    row[part + "_visible"] = int(i != 15 or part != "back")
                rows.append(row)
                image = rng.integers(256, size=(100, 100, 3), dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(root / "train" / f"bird{i}.jpg"), image))
            frame = pd.DataFrame(rows)
            frame.to_csv(root / "train.csv", index=False)
            splits = root / "splits"
            splits.mkdir()
            for name, subset in zip(("train", "validation", "test"), (frame[:12], frame[12:14], frame[14:])):
                subset[["id"]].to_csv(splits / f"{name}.csv", index=False)

            # Đối chiếu điểm tổng hợp với đúng dòng thắng validation, kể cả khi hòa.
            config = dict(data_dir=root, split_dir=splits, output_dir=root, jobs=1, seed=0, pca_components=5)
            results = run_benchmark(config, smoke=True)
            self.assertEqual(len(results), 16)
            winner = results.loc[results.pck_validation.idxmax()]
            selected = json.loads((root / "smoke/classical_selection.json").read_text())
            for field in ("model", "augmentation", "tta"):
                self.assertEqual(selected[field], winner[field])
            parts = pd.read_csv(root / "smoke/classical_test_parts.csv")
            self.assertEqual(tuple(parts.part), PARTS)
            self.assertEqual(parts.visible.sum(), 29)
            self.assertEqual(parts.correct.sum() / 29, winner.pck_test)
            self.assertTrue((parts.correct + parts.missed == parts.visible).all())

            # Ghép đúng hai chế độ TTA của cùng mô hình và cùng chế độ huấn luyện.
            paired = pd.read_csv(root / "smoke/classical_tta_parts.csv")
            scores = results.loc[(results.model == winner.model) &
                                 (results.augmentation == winner.augmentation)]
            single = paired.correct - paired.gained_vs_single + paired.lost_vs_single
            self.assertEqual(single.sum() / 29, scores.loc[~scores.tta, "pck_test"].item())
            self.assertEqual(paired.correct.sum() / 29, scores.loc[scores.tta, "pck_test"].item())
