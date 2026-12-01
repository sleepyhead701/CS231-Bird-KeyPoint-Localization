"""HOG + pooled Lab. Preserve the original 128-pixel feature geometry."""
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from src.data.dataset import FLIP_PARTS, landmarks as read_landmarks

SIZE = 128
CENTER = (SIZE - 1) / 2
FLIP = list(FLIP_PARTS)
thread_local = threading.local()
TTA_VIEWS = [(scale, flip) for scale in (1.0, 0.90, 1.10) for flip in (False, True)]

def describe(image):
    if not hasattr(thread_local, "hog"):
        thread_local.hog = cv2.HOGDescriptor((SIZE, SIZE), (32, 32), (16, 16), (16, 16), 9)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hog = thread_local.hog.compute(gray).reshape(-1)
    hog = hog / max(np.linalg.norm(hog), 1e-8)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    pooled = cv2.resize(lab, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    color = (pooled / 255.0 - 0.5).reshape(-1) * (0.65 / 8)
    return np.concatenate((hog, color))


def encode_view(image, base, zoom, flip, angle=0, shift=(0, 0), contrast=1, brightness=0):
    affine = cv2.getRotationMatrix2D((CENTER, CENTER), angle, zoom)
    affine[:, 2] += shift
    if flip:
        affine[0] *= -1
        affine[0, 2] += SIZE - 1
    mapping = (affine @ base).astype(np.float32)
    view = cv2.warpAffine(image, mapping, (SIZE, SIZE), borderValue=(128, 128, 128))
    if contrast != 1 or brightness != 0:
        view = np.clip(view.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)
    return describe(view), mapping, flip


def features_for(rows, folder, training, seed=0, jobs=8):
    items = list(rows[["id", "width", "height", "box_x", "box_y", "box_w", "box_h"]].itertuples(index=False))
    xyz, visible = read_landmarks(rows) if training else (None, None)

    def extract(index):
        row = items[index]
        path = Path(folder) / f"{row.id}.jpg"
        flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        image = cv2.imread(str(path), flags)
        if image is None or image.shape[:2] != (row.height, row.width):
            raise ValueError(f"Thiếu ảnh hoặc kích thước khác CSV {path}")
        scale = SIZE / (1.30 * max(row.box_w, row.box_h))
        cx = row.box_x + row.box_w / 2
        cy = row.box_y + row.box_h / 2
        base = np.array([[scale, 0, CENTER - scale * cx], [0, scale, CENTER - scale * cy], [0, 0, 1]])
        if training:
            rng = np.random.default_rng(np.random.SeedSequence((seed, index)))
            augmented = dict(
                zoom=rng.uniform(0.86, 1.14), flip=bool(rng.integers(2)),
                angle=rng.uniform(-18, 18), shift=rng.uniform(-0.06 * SIZE, 0.06 * SIZE, 2),
                contrast=rng.uniform(0.88, 1.12), brightness=rng.uniform(-12, 12),
            )
            views = [encode_view(image, base, 1, False), encode_view(image, base, 1, True),
                     encode_view(image, base, **augmented)]
            targets, masks = [], []
            for _, matrix, flip in views:
                points = xyz[index] @ matrix[:, :2].T + matrix[:, 2]
                mask = visible[index] & ((points >= 0) & (points <= SIZE - 1)).all(axis=1)
                targets.append((points[FLIP] if flip else points) / (SIZE - 1))
                masks.append(mask[FLIP] if flip else mask)
            return np.stack([view[0] for view in views]), np.stack(targets), np.stack(masks)

        views = [encode_view(image, base, zoom, flip) for zoom, flip in TTA_VIEWS]
        return np.stack([view[0] for view in views]), np.stack([view[1] for view in views])

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        encoded = list(pool.map(extract, range(len(items))))
    return tuple(np.stack(group) for group in zip(*encoded))


def to_original(points, matrices):
    points = points.copy()
    for view, (_, flip) in enumerate(TTA_VIEWS):
        if flip:
            points[:, view] = points[:, view][:, FLIP]
    inverse = np.linalg.inv(matrices[..., :2])
    local = points * (SIZE - 1) - matrices[..., 2][:, :, None, :]
    return local @ inverse.swapaxes(-1, -2)
