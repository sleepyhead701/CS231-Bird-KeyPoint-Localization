"""Checkpoint-compatible inference and affine-aligned heatmap TTA."""
from pathlib import Path
import zipfile
import numpy as np
import torch
from torch.nn import functional as F

from src.data.dataset import PARTS, SIZE, SIDE, STRIDE, FLIP_PARTS, make_crops, resolve_test, read_table
from src.data.transforms import normalize
from src.evaluation.benchmark import prediction_table
from src.evaluation.scorer import load_submission
from .models import build_model


def load_checkpoint(path, device, expected_name=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    name = config["name"]
    if expected_name is not None and name != expected_name:
        raise ValueError(f"Expected {expected_name}, checkpoint contains {name}")
    if config.get("size", SIZE) != SIZE or tuple(saved.get("parts", PARTS)) != PARTS:
        raise ValueError("Checkpoint geometry or landmark order differs")
    model = build_model(name, pretrained=False)
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device=device, memory_format=torch.channels_last).eval(), saved


def decode(prob, smooth=False):
    # Trung bình trọng số trong lân cận đỉnh 5×5 để lấy tọa độ dưới mức một ô heatmap.
    grid = torch.arange(SIDE, device=prob.device, dtype=torch.float32)
    peak_map = F.avg_pool2d(prob, 3, stride=1, padding=1) if smooth else prob
    peak = peak_map.flatten(2).argmax(dim=-1)
    x_peak, y_peak = peak % SIDE, peak // SIDE
    keep_x = (grid - x_peak[..., None]).abs() <= 2
    keep_y = (grid - y_peak[..., None]).abs() <= 2
    local = prob * keep_x[..., None, :] * keep_y[..., :, None]
    mass = local.sum(dim=(-2, -1)).clamp_min(1e-8)
    x = (local.sum(dim=-2) * grid).sum(dim=-1) / mass
    y = (local.sum(dim=-1) * grid).sum(dim=-1) / mass
    return torch.stack((x, y), dim=-1) * STRIDE


def heatmap_pair(model, x, factor):
    grid = torch.arange(SIDE, device=x.device, dtype=torch.float32)
    if factor != 1:
        theta = x.new_tensor([[1 / factor, 0, 0], [0, 1 / factor, 0]])
        theta = theta[None].expand(len(x), -1, -1)
        x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=True), align_corners=True)
    x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast(x.device.type, enabled=x.device.type == "cuda", dtype=torch.float16):
        raw = model(x)
        mirrored = model(x.flip(-1).contiguous(memory_format=torch.channels_last))
    normal = raw.float().flatten(2).softmax(-1).reshape(raw.shape)
    flipped = mirrored.float().flatten(2).softmax(-1).reshape(mirrored.shape)[:, FLIP_PARTS]

    center = (SIZE - 1) / (2 * STRIDE)
    coord = (grid - center) * factor + center
    axis = 2 * coord / (SIDE - 1) - 1
    mirror_axis = 2 * (2 * center - coord) / (SIDE - 1) - 1
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    yy_flip, xx_flip = torch.meshgrid(axis, mirror_axis, indexing="ij")
    if factor != 1:
        unwarp = torch.stack((xx, yy), dim=-1)[None].expand(len(x), -1, -1, -1)
        normal = F.grid_sample(normal, unwarp, align_corners=True)
    unflip = torch.stack((xx_flip, yy_flip), dim=-1)[None].expand(len(x), -1, -1, -1)
    flipped = F.grid_sample(flipped, unflip, align_corners=True)
    combined = normal + flipped
    return combined / combined.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)

@torch.inference_mode()
def predict(model, name, images, scales, offsets, device, batch_size=64, tta="flip", smooth=False):
    if len(images) == 0 or batch_size < 1 or tta not in ("none", "flip", "multiscale"):
        raise ValueError("Invalid inference inputs")
    model.eval()
    points = []
    for start in range(0, len(images), batch_size):
        x = normalize(images[start:start + batch_size], device).contiguous(memory_format=torch.channels_last)
        if name.endswith("_regression"):
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                raw = model(x)
            xy = (raw.float().view(-1, len(PARTS), 2) + 0.5) * SIZE
            if name == "plain_cnn_regression" and tta != "none":
                if tta != "flip":
                    raise ValueError("Plain coordinate regression supports none and flip only")
                with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                    mirrored = model(x.flip(-1).contiguous(memory_format=torch.channels_last))
                other = (mirrored.float().view_as(xy)[:, FLIP_PARTS] + 0.5) * SIZE
                other[..., 0] = SIZE - 1 - other[..., 0]
                xy = (xy + other) * 0.5
        else:
            if tta == "none":
                with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                    raw = model(x)
                probabilities = raw.float().flatten(2).softmax(-1).reshape(raw.shape)
            else:
                probabilities = heatmap_pair(model, x, 1.0)
                if tta == "multiscale":
                    probabilities = (probabilities + heatmap_pair(model, x, 0.9) + heatmap_pair(model, x, 1.1)) / 3
            xy = decode(probabilities, smooth)
        points.append(xy.cpu().numpy())
    return (np.concatenate(points) - offsets[:, None, :]) / scales[:, None, None]


def export_tests(config, device):
    model, _ = load_checkpoint(config["checkpoint"], device, config["model"])
    train_ids = set(read_table(config["data_dir"] / "train.csv").id)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for split in config.get("test_splits", ["public_test", "private_test"]):
        rows, folder = resolve_test(config["data_dir"], split)
        if not set(rows.id).isdisjoint(train_ids):
            raise ValueError(f"{split} overlaps training IDs")
        images, scales, offsets = make_crops(rows, folder, config["model"] != "resnet18_regression")
        xy = predict(model, config["model"], images, scales, offsets, device,
                     config["batch_size"], config["tta"], config["smooth"])
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite prediction")
        xy = np.clip(xy, 0, rows[["width", "height"]].to_numpy()[:, None, :] - 1)
        frame = prediction_table(rows, xy)
        path = output / f"submission_{split}.zip"
        # Write to a unique temporary file so interrupted exports preserve the previous result.
        import tempfile
        with tempfile.NamedTemporaryFile(dir=output, suffix=".zip", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("submission.csv", frame.to_csv(index=False, float_format="%.3f"))
            parsed = load_submission(temporary)
            if parsed is None or set(parsed) != set(frame.id):
                raise ValueError(f"Invalid submission {temporary}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        paths.append(path)
        print(f"{path.name} | {len(rows)} images | {len(frame)} points", flush=True)
    return paths
