# =========================
# src/model.py
# =========================
import torch
import torch.nn as nn


class SmallGestureCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# --- MobileNetV2 transfer-learning option ---
try:
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
except Exception:
    mobilenet_v2 = None
    MobileNet_V2_Weights = None


class MobileNetV2TL(nn.Module):
    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        if mobilenet_v2 is None:
            raise ImportError("torchvision is required for MobileNetV2TL")
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v2(weights=weights)
        in_ch = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        return self.backbone(x)


def build_model(name: str, num_classes: int = 10, pretrained: bool = True):
    name = (name or 'cnn').lower()
    if name in ('cnn', 'small', 'baseline'):
        return SmallGestureCNN(num_classes)
    elif name in ('mobilenet', 'mobilenetv2', 'mnv2'):
        return MobileNetV2TL(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model name: {name}")
