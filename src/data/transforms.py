"""ImageNet normalization and coordinate-aware CNN augmentation."""
import math
import torch
from torch.nn import functional as F
from .dataset import SIZE, FLIP_PARTS


def normalize(images, device):
    batch = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float()
    mean = batch.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = batch.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (batch / 255.0 - mean) / std


def augment(x, xy, visible, strong=False):
    device = x.device
    # Ma trận affine biến đổi điểm từ ảnh đầu vào sang ảnh tăng cường.
    batch = len(x)
    rand = torch.rand((batch, 15 if strong else 7), device=device)
    angle = (rand[:, 0] - 0.5) * math.radians(56 if strong else 40)
    zoom = (0.80 + 0.40 * rand[:, 1]) if strong else (0.85 + 0.30 * rand[:, 1])
    sign = torch.where(rand[:, 2] < 0.5, -1.0, 1.0)
    cosine, sine = torch.cos(angle), torch.sin(angle)
    rotation = torch.stack((cosine, -sine, sine, cosine), dim=-1).reshape(-1, 2, 2)
    linear = rotation * zoom[:, None, None]
    linear[:, :, 0] *= sign[:, None]
    shift = (rand[:, 3:5] - 0.5) * (0.22 if strong else 0.18)
    inverse = linear.transpose(1, 2) / zoom[:, None, None].square()
    translation = -(inverse @ shift.unsqueeze(-1))
    theta = torch.cat((inverse, translation), dim=-1)
    sample_grid = F.affine_grid(theta, x.shape, align_corners=True)
    x = F.grid_sample(x, sample_grid, align_corners=True)
    x = x * (0.8 + 0.4 * rand[:, 5, None, None, None]) + (rand[:, 6, None, None, None] - 0.5) * 0.5

    if strong:
        # Jitter theo kênh và che một vùng nhỏ để mô phỏng nền hoặc vật cản.
        x = x * (0.85 + 0.30 * rand[:, 7:10, None, None])
        axis = torch.linspace(0, 1, SIZE, device=device)
        centers = 0.15 + 0.70 * rand[:, 10:12]
        half_size = 0.055 + 0.065 * rand[:, 12:14]
        span_x = (axis - centers[:, 0, None]).abs() < half_size[:, 0, None]
        span_y = (axis - centers[:, 1, None]).abs() < half_size[:, 1, None]
        occluded = span_y[:, :, None] & span_x[:, None, :] & (rand[:, 14, None, None] < 0.25)
        x = x.masked_fill(occluded[:, None], 0)

    xy = xy * (2 / (SIZE - 1)) - 1
    xy = xy @ linear.transpose(1, 2) + shift[:, None, :]
    visible = visible & (xy.abs() <= 1).all(dim=-1)
    flip = sign < 0
    xy = torch.where(flip[:, None, None], xy[:, FLIP_PARTS], xy)
    visible = torch.where(flip[:, None], visible[:, FLIP_PARTS], visible)
    return x, (xy + 1) * ((SIZE - 1) / 2), visible
