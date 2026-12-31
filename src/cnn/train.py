"""Training with validation checkpoint selection and the original masked loss."""
import hashlib
import math
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import torch

from src.data.dataset import BirdDataset, PARTS, SIZE, SIDE, STRIDE, read_table
from src.data.split import load_splits
from src.data.transforms import augment, normalize
from src.evaluation.benchmark import pck
from .models import build_model
from .predict import predict


def setup_device(requested="auto"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    return device


def heatmap_loss(logits, xy, visible):
    # Phân phối Gaussian tâm liên tục, không làm tròn tọa độ nhãn.
    grid = torch.arange(SIDE, device=logits.device, dtype=torch.float32)
    xy = xy / STRIDE
    dx = grid - xy[..., 0, None]
    dy = grid - xy[..., 1, None]
    target = (-(dy[..., :, None].square() + dx[..., None, :].square()) / (2 * 1.35**2))
    target = target.flatten(2).softmax(dim=-1)
    log_prob = logits.float().flatten(2).log_softmax(dim=-1)
    per_point = -(target * log_prob).sum(dim=-1)
    return (per_point * visible).sum() / visible.sum().clamp_min(1)

def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fit(config, device, smoke=False, force=False):
    config = dict(config)
    name = config["model"]
    seed = config["seed"]
    epochs = 1 if smoke else config["epochs"]
    output = Path(config["output_dir"]) / ("smoke" if smoke else "checkpoints")
    path = output / f"{name}.pt"
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists. Use --force to replace this training output.")
    rows = read_table(config["data_dir"] / "train.csv")
    splits = load_splits(rows, config["split_dir"])
    train_rows, val_rows = splits["train"], splits["validation"]
    if smoke:
        train_rows, val_rows = train_rows.iloc[:128], val_rows.iloc[:32]
    use_box = name != "resnet18_regression"
    data = BirdDataset(train_rows, config["data_dir"] / "train", use_box)
    validation = BirdDataset(val_rows, config["data_dir"] / "train", use_box)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    warm_start = config.get("init_checkpoint")
    model = build_model(name, pretrained=config["pretrained"] and not warm_start and not smoke)
    if warm_start:
        saved = torch.load(warm_start, map_location="cpu", weights_only=True)
        if saved["config"]["name"] != "convnext_tiny_heatmap" or not name.startswith("convnext_"):
            raise ValueError("Warm-start requires a ConvNeXt-Tiny heatmap reference")
        if saved["config"].get("size", SIZE) != SIZE:
            raise ValueError("Warm-start crop geometry differs")
        missing, unexpected = model.load_state_dict(saved["model"], strict=False)
        if unexpected or any(not key.startswith("edge_projection.") for key in missing):
            raise ValueError(f"Incompatible warm-start state {missing}, {unexpected}")
    model = model.to(device=device, memory_format=torch.channels_last)
    torch.manual_seed(seed)
    if name not in ("resnet18_regression", "resnet18_crop_regression"):
        groups = [
            {"params": model.encoder.parameters(), "lr": config["backbone_lr"]},
            {"params": [p for key, p in model.named_parameters() if not key.startswith("encoder.")],
             "lr": config["head_lr"]},
        ]
    else:
        groups = [{"params": model.parameters(), "lr": config["head_lr"]}]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4, fused=device.type == "cuda")
    batch_size = config["batch_size"]
    if batch_size < 2 or epochs < 1:
        raise ValueError("Training requires batch_size >= 2 and epochs >= 1")
    steps = math.ceil(len(data) / batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups], epochs=epochs, steps_per_epoch=steps,
        pct_start=config["pct_start"], div_factor=config["div_factor"],
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    targets = torch.from_numpy(data.xy)
    visibility = torch.from_numpy(data.visible)
    best_score, best_epoch, history = -1.0, 0, []
    started = time.perf_counter()
    serialized_config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    serialized_config.update(name=name, size=SIZE, epochs=epochs, smoke=smoke)
    split_text = "\n".join(f"{name}:{','.join(part.id)}" for name, part in splits.items())
    split_hash = hashlib.sha256(split_text.encode()).hexdigest()
    default_tta = "none" if name in ("resnet18_regression", "resnet18_crop_regression") else "flip"
    validation_tta = config.get("validation_tta", default_tta)
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for indices in np.array_split(rng.permutation(len(data)), steps):
            images = normalize(data.images[indices], device)
            target = targets[indices].to(device)
            mask = visibility[indices].to(device)
            if use_box and config["augmentation"] != "none":
                images, target, mask = augment(images, target, mask, config["augmentation"] == "strong")
            images = images.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                raw = model(images)
                if not name.endswith("_regression"):
                    loss = heatmap_loss(raw, target, mask)
                else:
                    error = (raw.float().view_as(target) - (target / SIZE - 0.5)).abs().sum(-1)
                    loss = (error * mask).sum() / mask.sum().clamp_min(1)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.detach())
        xy = predict(model, name, validation.images, validation.scales, validation.offsets, device,
                     batch_size, validation_tta, False)
        score = float(pck(val_rows, xy))
        history.append({"epoch": epoch, "loss": torch.stack(losses).mean().item(),
                        "validation": score, "elapsed_seconds": time.perf_counter() - started})
        if score > best_score:
            best_score, best_epoch = score, epoch
            weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            save_checkpoint(path, {"config": serialized_config, "parts": list(PARTS),
                                   "model": weights, "val": score, "epoch": epoch, "split_sha256": split_hash})
        pd.DataFrame(history).to_csv(output / f"{name}_history.csv", index=False)
        print(f"{name} | {epoch}/{epochs} | validation {score:.4%}", flush=True)
    print(f"Best epoch {best_epoch} | {best_score:.4%} | {path}", flush=True)
    return path
