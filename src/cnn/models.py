"""CNN architectures retaining parameter names from the original checkpoints."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from src.data.dataset import PARTS, SIDE, STRIDE

MODEL_NAMES = (
    "plain_cnn_heatmap", "plain_cnn_regression",
    "resnet18_regression", "resnet18_crop_regression", "resnet18_heatmap", "efficientnet_b2_heatmap",
    "convnext_tiny_heatmap", "convnext_control_heatmap",
    "convnext_aug_heatmap", "convnext_sobel_heatmap",
)

def plain_encoder(pretrained):
    if pretrained:
        raise ValueError("The plain CNN is trained from scratch. Set pretrained: false.")
    blocks = nn.ModuleList()
    in_channels = 3
    for level, out_channels in enumerate(PLAIN_CHANNELS):
        blocks.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2 if level == 0 else 1,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(),
            nn.MaxPool2d(2),
        ))
        in_channels = out_channels
    return blocks


PLAIN_CHANNELS = (32, 64, 128, 256)


class PlainCoordinateCNN(nn.Module):
    """Same four convolution blocks as the heatmap model, with GAP and 15 (x, y) pairs."""
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder = plain_encoder(pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(PLAIN_CHANNELS[-1], 2 * len(PARTS))
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        for block in self.encoder:
            x = block(x)
        return self.fc(self.pool(x).flatten(1))


class HeatmapNet(nn.Module):
    def __init__(self, backbone, pretrained):
        super().__init__()
        if backbone == "plain_cnn":
            channels = PLAIN_CHANNELS
            self.encoder = plain_encoder(pretrained)
        elif backbone == "resnet18":
            net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            self.encoder = nn.ModuleList([
                nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1),
                net.layer2, net.layer3, net.layer4,
            ])
            channels = (64, 128, 256, 512)
        elif backbone == "efficientnet_b2":
            weights = models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b2(weights=weights)
            self.encoder = nn.ModuleList([
                net.features[:3], net.features[3], net.features[4:6], net.features[6:8],
            ])
            channels = (24, 48, 120, 352)
        elif backbone == "convnext_tiny":
            net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
            self.encoder = nn.ModuleList([
                nn.Sequential(net.features[i], net.features[i + 1]) for i in range(0, 8, 2)
            ])
            channels = (96, 192, 384, 768)

        else:
            raise ValueError(f"Unsupported CNN backbone {backbone}")

        width = 64
        self.lateral = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, width, 1, bias=False), nn.BatchNorm2d(width))
            for c in channels
        ])
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, len(PARTS), 1),
        )

    def fused_features(self, x):
        pyramid = []
        for stage, projection in zip(self.encoder, self.lateral):
            x = stage(x)
            pyramid.append(projection(x))
        fused = pyramid[-1]
        for skip in reversed(pyramid[:-1]):
            fused = skip + F.interpolate(fused, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return fused

    def forward(self, x):
        return self.head(self.fused_features(x))


class SobelHeatmap(HeatmapNet):
    def __init__(self):
        super().__init__("convnext_tiny", pretrained=False)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8
        self.register_buffer("sobel", torch.stack((sobel_x, sobel_x.T))[:, None], persistent=False)
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1), persistent=False)
        axis = torch.linspace(-1, 1, SIDE)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("position", torch.stack((xx, yy))[None], persistent=False)
        self.edge_projection = nn.Sequential(
            nn.Conv2d(6, 24, 3, padding=1), nn.GELU(),
            nn.Conv2d(24, 64, 1, bias=False),
        )
        nn.init.zeros_(self.edge_projection[-1].weight)

    def forward(self, x):
        gray = (x * self.luma).sum(dim=1, keepdim=True)
        gradient = F.conv2d(gray, self.sobel, padding=1).float()
        magnitude = (gradient.square().sum(dim=1, keepdim=True) + 1e-6).sqrt()
        pooled = F.avg_pool2d(torch.cat((gray, gradient, magnitude), dim=1), STRIDE)
        features = torch.cat((pooled, self.position.expand(len(x), -1, -1, -1)), dim=1)
        return self.head(self.fused_features(x) + self.edge_projection(features))

def build_model(name, pretrained=False):
    if name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model {name}. Expected one of {MODEL_NAMES}")
    if name == "plain_cnn_regression":
        return PlainCoordinateCNN(pretrained)
    if name in ("resnet18_regression", "resnet18_crop_regression"):
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 2 * len(PARTS))
        nn.init.zeros_(model.fc.bias)
        return model
    if name == "convnext_sobel_heatmap":
        return SobelHeatmap()
    backbone = "convnext_tiny" if name.startswith("convnext_") else name.removesuffix("_heatmap")
    return HeatmapNet(backbone, pretrained)
